// =============================================================================
// core/machine.cpp — Full-System Multi-Hart RISC-V Machine & Dispatcher Loop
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
#include <thread>

#include <fmt/format.h>
#include <spdlog/sinks/stdout_color_sinks.h>

#include "core/trap.hpp"
#include "debug/disassembler.hpp"
#include "debug/gdb_stub.hpp"
#include "debug/gdb_target.hpp"
#include "ir/ir_interpreter.hpp"
#include "ir/ir_printer.hpp"
#include "loader/boot_loader.hpp"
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

// Tracks the active hart executing on the current host thread so device
// callbacks (`SifiveTest`, `VirtioBlk`) can safely identify the local hart
// without ever mutating another hart's `CpuState::exec_budget`.
thread_local uint32_t g_tls_hart_id = 0U;
thread_local CpuState* g_tls_cpu = nullptr;

class CurrentHartGuard {
 public:
  CurrentHartGuard(uint32_t hart_id, CpuState* cpu) noexcept
      : prev_id_(g_tls_hart_id), prev_cpu_(g_tls_cpu) {
    g_tls_hart_id = hart_id;
    g_tls_cpu = cpu;
  }

  ~CurrentHartGuard() noexcept {
    g_tls_hart_id = prev_id_;
    g_tls_cpu = prev_cpu_;
  }

  CurrentHartGuard(const CurrentHartGuard&) = delete;
  CurrentHartGuard& operator=(const CurrentHartGuard&) = delete;

 private:
  uint32_t prev_id_;
  CpuState* prev_cpu_;
};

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

uint64_t ComputeWallWfiWaitUs(uint64_t ticks_left, uint64_t hz) noexcept {
  constexpr uint64_t kMinWaitUs = 50ULL;
  constexpr uint64_t kMaxWaitUs = 2000ULL;
  constexpr uint64_t kUsPerSec = 1'000'000ULL;

  if (ticks_left == 0ULL) {
    return kMinWaitUs;
  }

  const uint64_t safe_hz = std::max<uint64_t>(1ULL, hz);
  // Saturate at `kMaxWaitUs` (2 ms = 1/500 s) before multiplying so portable
  // 64-bit arithmetic never overflows for arbitrary timer frequencies.
  const uint64_t max_ticks_for_cap =
      (safe_hz / 500ULL) + ((safe_hz % 500ULL) != 0ULL ? 1ULL : 0ULL);
  if (ticks_left >= max_ticks_for_cap) {
    return kMaxWaitUs;
  }

  const uint64_t us = (ticks_left <= (std::numeric_limits<uint64_t>::max() / kUsPerSec))
                          ? ((ticks_left * kUsPerSec) / safe_hz)
                          : (ticks_left / std::max<uint64_t>(1ULL, safe_hz / kUsPerSec));
  return std::clamp(us, kMinWaitUs, kMaxWaitUs);
}

uint32_t BuildTbFlags(const CsrBank& csrs, const CpuState& cpu, Addr pc, bool pcrel) noexcept {
  const uint32_t satp_active = ((csrs.Satp() >> csr::kSatpModeShift) != 0ULL) ? 1U : 0U;
  const uint32_t straddle = ((pc & kPageMask) == kStraddlePageOffset) ? 2U : 0U;
  const uint32_t fs_state = static_cast<uint32_t>(csrs.FsState()) << 2;
  const uint32_t frm_invalid = ((((cpu.fcsr >> csr::kFrmShift) & csr::kFrmMask) >= 5ULL) ? 1U : 0U)
                               << 4;
  const uint32_t pcrel_flag = pcrel ? (1U << 5) : 0U;
  return satp_active | straddle | fs_state | frm_invalid | pcrel_flag;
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

// Bridges `GdbStub` to Hart 0's CPU, CSRs, side-effect-free MMU, and breakpoint
// sets (`--smp 1` only) without exposing `Machine` internals in `gdb_stub.hpp`.
class Machine::GdbAdapter final : public GdbTarget {
 public:
  explicit GdbAdapter(Machine& machine) : machine_(machine) {}

  const IsaConfig& Isa() const noexcept override { return machine_.isa_; }

  std::span<const GdbCsrEntry> CsrList() const noexcept override { return machine_.gdb_csr_list_; }

  bool ReadReg(uint32_t regnum, std::vector<uint8_t>& out) const override {
    const Hart& hart = *machine_.harts_[0];
    if (regnum < kGdbRegCountGpr) {
      StoreLe64(hart.cpu.gpr[regnum], out);
      return true;
    }

    if (regnum == kGdbRegPc) {
      StoreLe64(hart.cpu.pc, out);
      return true;
    }

    if (regnum >= kGdbRegFprBase && regnum < kGdbRegFprBase + kGdbRegCountFpr) {
      if (!machine_.isa_.Has(IsaExt::F)) {
        return false;
      }
      const uint64_t raw = hart.cpu.fpr[regnum - kGdbRegFprBase];
      if (machine_.isa_.Has(IsaExt::D)) {
        StoreLe64(raw, out);
      } else {
        StoreLe32(static_cast<uint32_t>(raw), out);
      }
      return true;
    }

    if (regnum == kGdbRegPriv) {
      StoreLe64(static_cast<uint64_t>(hart.cpu.priv), out);
      return true;
    }

    if (regnum > kGdbRegCsrBase && regnum < kGdbRegCsrBase + CsrBank::kCsrSpaceSize) {
      const uint16_t addr = static_cast<uint16_t>(regnum - kGdbRegCsrBase);
      const CsrResult res = hart.csrs.DebugRead(addr, hart.cpu);
      if (!res.ok) {
        return false;
      }
      StoreLe64(res.value, out);
      return true;
    }

    return false;
  }

  bool WriteReg(uint32_t regnum, std::span<const uint8_t> data) override {
    Hart& hart = *machine_.harts_[0];
    if (regnum == 0U) {
      return data.size() == 8U;  // `x0` is architecturally hardwired to zero.
    }

    if (regnum < kGdbRegCountGpr) {
      if (data.size() != 8U) {
        return false;
      }
      hart.cpu.gpr[regnum] = LoadLe64(data);
      return true;
    }

    if (regnum == kGdbRegPc) {
      if (data.size() != 8U) {
        return false;
      }
      hart.cpu.pc = LoadLe64(data);
      hart.env.wfi_requested = false;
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
        hart.cpu.fpr[idx] = LoadLe64(data);
      } else {
        if (data.size() != 4U) {
          return false;
        }
        // NaN-box single-precision writes into 64-bit FPR storage.
        hart.cpu.fpr[idx] = 0xFFFF'FFFF'0000'0000ULL | static_cast<uint64_t>(LoadLe32(data));
      }
      if (hart.csrs.MarkFsDirty()) {
        machine_.FlushVaddrJit(hart);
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
      hart.cpu.priv = static_cast<PrivMode>(val);
      hart.mmu.SyncActiveTlb(hart.cpu, hart.csrs);
      machine_.SyncPrivJit(hart, hart.cpu.priv);
      return true;
    }

    if (regnum > kGdbRegCsrBase && regnum < kGdbRegCsrBase + CsrBank::kCsrSpaceSize) {
      if (data.size() != 8U) {
        return false;
      }
      const uint16_t addr = static_cast<uint16_t>(regnum - kGdbRegCsrBase);
      const uint8_t old_fs_state = hart.csrs.FsState();
      const bool old_frm_invalid = (((hart.cpu.fcsr >> csr::kFrmShift) & csr::kFrmMask) >= 5ULL);
      bool context_changed = false;
      if (!hart.csrs.DebugWrite(addr, hart.cpu, LoadLe64(data), context_changed)) {
        return false;
      }
      const uint8_t new_fs_state = hart.csrs.FsState();
      const bool new_frm_invalid = (((hart.cpu.fcsr >> csr::kFrmShift) & csr::kFrmMask) >= 5ULL);
      if (context_changed) {
        if (addr == csr::kSatp) {
          hart.mmu.FlushSv39Tlb();
        }
        hart.mmu.SyncActiveTlb(hart.cpu, hart.csrs);
        machine_.FlushVaddrJit(hart);
      } else if (new_fs_state != old_fs_state || new_frm_invalid != old_frm_invalid) {
        // `TbKey::flags` specializes on `FsState()` and `frm_invalid`, so FP CSR
        // mutations (`fflags`/`frm`/`fcsr`) must invalidate vaddr TB bindings.
        machine_.FlushVaddrJit(hart);
      }
      return true;
    }

    return false;
  }

  bool ReadMemory(Addr vaddr, size_t len, std::vector<uint8_t>& out) const override {
    const Hart& hart = *machine_.harts_[0];
    out.resize(len);
    if (len == 0U) {
      return true;
    }
    return hart.mmu.DebugRead(hart.cpu, hart.csrs, vaddr, len, out.data());
  }

  bool WriteMemory(Addr vaddr, std::span<const uint8_t> data) override {
    Hart& hart = *machine_.harts_[0];
    if (data.empty()) {
      return true;
    }
    return hart.mmu.DebugWrite(hart.cpu, hart.csrs, vaddr, data.size(), data.data());
  }

  bool AddBreakpoint(Addr vaddr, bool is_hw) override {
    auto& specific = is_hw ? machine_.hw_breakpoints_ : machine_.sw_breakpoints_;
    specific.insert(vaddr);
    const bool newly_added = machine_.all_breakpoints_.insert(vaddr).second;
    if (newly_added) {
      // Flush cached multi-instruction TBs so no previously compiled block
      // spans across `vaddr` or chains directly into it.
      machine_.FlushAllJit(*machine_.harts_[0]);
    }
    return true;
  }

  bool RemoveBreakpoint(Addr vaddr, bool is_hw) override {
    auto& specific = is_hw ? machine_.hw_breakpoints_ : machine_.sw_breakpoints_;
    specific.erase(vaddr);
    if (!machine_.sw_breakpoints_.contains(vaddr) && !machine_.hw_breakpoints_.contains(vaddr)) {
      if (machine_.all_breakpoints_.erase(vaddr) > 0U) {
        machine_.FlushAllJit(*machine_.harts_[0]);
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
      machine_.FlushAllJit(*machine_.harts_[0]);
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
    const RuntimeHelperTable& helpers, ExecStats* stats, Arm64BackendConfig backend_cfg,
    size_t code_cache_bytes) {
  auto trampoline_res = Arm64Trampoline::Create();
  if (!trampoline_res.IsOk()) {
    return trampoline_res.GetStatus();
  }
  auto cache_res = CodeCache::Create(code_cache_bytes);
  if (!cache_res.IsOk()) {
    return cache_res.GetStatus();
  }
  return std::unique_ptr<JitState>(new JitState(std::move(trampoline_res).Value(),
                                                std::move(cache_res).Value(), helpers, stats,
                                                backend_cfg));
}

Machine::Hart::Hart(uint32_t id, const IsaConfig& isa, const RuntimeHelperTable& helpers,
                    AddressSpace& bus, std::function<void(uint64_t)> on_code_page_write,
                    bool smp_mode)
    : hart_id(id),
      tlb(),
      csrs(isa),
      translator(isa, helpers),
      mmu(bus, tlb, std::move(on_code_page_write), smp_mode) {}

Machine::Machine(const MachineConfig& cfg, const IsaConfig& isa, AddressSpace bus)
    : cfg_(cfg),
      logger_(std::make_shared<spdlog::logger>(
          "prism-rv", std::make_shared<spdlog::sinks::stderr_color_sink_mt>())),
      isa_(isa),
      bus_(std::move(bus)),
      helpers_(MakeDefaultRuntimeHelpers()),
      clint_(cfg.num_harts),
      plic_(cfg.num_harts),
      sifive_test_([this](int exit_code) { RequestStop(exit_code); }),
      uart_(plic_, Uart16550::kDefaultIrq),
      virtio_blk_(bus_, plic_, VirtioBlk::kDefaultIrq,
                  [this](uint64_t paddr) {
                    const int32_t origin =
                        (g_tls_cpu != nullptr) ? static_cast<int32_t>(g_tls_hart_id) : -1;
                    BroadcastCodePageWrite(paddr, origin);
                  }),
      insns_per_tick_(std::max<uint64_t>(1ULL, cfg_.insns_per_tick)) {
  hart_next_timer_.fill(std::numeric_limits<uint64_t>::max());
}

Result<std::unique_ptr<Machine>> Machine::Create(const MachineConfig& cfg) {
  if (cfg.kernel_path.empty()) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "MachineConfig::kernel_path must not be empty");
  }

  if (cfg.num_harts == 0U || cfg.num_harts > Clint::kMaxHarts) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                          "MachineConfig::num_harts must be in range 1..{} (got {})",
                          Clint::kMaxHarts, cfg.num_harts);
  }

  if (cfg.num_harts > 1U && !cfg.gdb_listen.empty()) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "Machine: --gdb is currently only supported with --smp 1");
  }

  if (cfg.bios_path.empty() && !cfg.initrd_path.empty()) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "Machine: --initrd requires --bios (OpenSBI firmware)");
  }

  if (cfg.bios_path.empty() && !cfg.dtb_dump_path.empty()) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "Machine: --dtb-dump requires --bios (OpenSBI firmware)");
  }

  auto dram_bytes_res = ComputeDramBytes(cfg.ram_mb);
  if (!dram_bytes_res.IsOk()) {
    return dram_bytes_res.GetStatus();
  }

  auto isa_res = IsaConfig::Parse(cfg.isa_str);
  if (!isa_res.IsOk()) {
    return isa_res.GetStatus();
  }

  // Reject reserved but unimplemented extensions (`V`, `Zbb`) before booting so
  // the guest never receives false hardware capabilities in `misa` or the DTB.
  if (isa_res.Value().UnimplementedMask() != 0ULL) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                          "Machine: unimplemented RV64 ISA extension(s) requested: {}",
                          isa_res.Value().FormatUnimplemented());
  }

  auto bus_res = AddressSpace::Create(kDramBase, dram_bytes_res.Value());
  if (!bus_res.IsOk()) {
    return bus_res.GetStatus();
  }

  std::unique_ptr<Machine> machine(new Machine(cfg, isa_res.Value(), std::move(bus_res).Value()));

  machine->logger_->set_pattern("%v");
  machine->ConfigureTracing();

  // Wire multi-hart WFI wakeup callbacks on CLINT IPIs and PLIC IRQs.
  if (cfg.num_harts > 1U) {
    machine->clint_.SetIpiWakeCallback(
        [raw = machine.get()](uint32_t /*target_hart*/) { raw->NotifyWakeAll(); });
    machine->plic_.SetIrqWakeCallback([raw = machine.get()]() { raw->NotifyWakeAll(); });
  }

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

  Addr entry_pc = 0;
  Addr dtb_addr = 0;
  Addr fw_dynamic_info_addr = 0;

  if (machine->cfg_.bios_path.empty()) {
    auto loaded_res = LoadElf64(machine->cfg_.kernel_path, machine->bus_);
    if (!loaded_res.IsOk()) {
      return loaded_res.GetStatus();
    }
    const LoadedElf& loaded = loaded_res.Value();
    entry_pc = loaded.entry_pc;
    machine->tohost_addr_ = loaded.tohost_addr;
  } else {
    BootLoadRequest boot_req{};
    boot_req.bios_path = machine->cfg_.bios_path;
    boot_req.kernel_path = machine->cfg_.kernel_path;
    boot_req.initrd_path = machine->cfg_.initrd_path;
    boot_req.cmdline =
        machine->cfg_.cmdline.empty() ? "console=ttyS0 earlycon=sbi" : machine->cfg_.cmdline;
    boot_req.dtb_dump_path = machine->cfg_.dtb_dump_path;
    boot_req.num_harts = cfg.num_harts;
    boot_req.isa = machine->isa_;
    boot_req.has_virtio_blk = machine->virtio_blk_.HasImage();

    auto boot_res = LoadFirmwareBootImages(boot_req, machine->bus_);
    if (!boot_res.IsOk()) {
      return boot_res.GetStatus();
    }
    entry_pc = boot_res.Value().entry_pc;
    dtb_addr = boot_res.Value().dtb_addr;
    fw_dynamic_info_addr = boot_res.Value().fw_dynamic_info_addr;

    // Drive CLINT `mtime` from the real host monotonic clock at 10 MHz to match
    // DTB `timebase-frequency`, preventing timer-interrupt storms and spurious
    // RCU stalls in Linux under fast JIT execution.
    machine->clint_.EnableWallClock(10'000'000ULL);
  }

  const bool smp_mode = (cfg.num_harts > 1U);
  const size_t code_cache_bytes = smp_mode ? kSmpCodeCacheBytes : CodeCache::kDefaultCapacityBytes;
  const Arm64BackendConfig backend_cfg{
      .enable_inline_stats = machine->cfg_.enable_inline_stats,
      .verify_ir = false,
  };

  machine->harts_.reserve(cfg.num_harts);
  for (uint32_t h = 0; h < cfg.num_harts; ++h) {
    auto code_page_cb = [raw = machine.get(), h](uint64_t paddr) {
      raw->BroadcastCodePageWrite(paddr, static_cast<int32_t>(h));
    };

    auto hart = std::make_unique<Hart>(h, machine->isa_, machine->helpers_, machine->bus_,
                                       code_page_cb, smp_mode);

    if (machine->cfg_.exec_mode == MachineConfig::ExecMode::JIT) {
      auto jit_res =
          JitState::Create(machine->helpers_, &hart->stats, backend_cfg, code_cache_bytes);
      if (!jit_res.IsOk()) {
        return jit_res.GetStatus();
      }
      hart->jit = std::move(jit_res).Value();
      hart->jit->tb_cache.SetActivePriv(PrivMode::MACHINE);
      hart->cpu.jump_cache_ptr = hart->jit->tb_cache.JumpCacheData();
    }

    hart->csrs.SetMtimeSource([raw = machine.get()]() { return raw->clint_.Mtime(); });

    hart->env.csrs = &hart->csrs;
    hart->env.mmu = &hart->mmu;
    hart->env.tlb = &hart->tlb;
    hart->env.bus = &machine->bus_;
    hart->env.mmio_amo_mutex = &machine->mmio_amo_mutex_;
    hart->env.stats = &hart->stats;
    hart->env.on_flush_vaddr_cache = [raw = machine.get(), h]() {
      raw->FlushVaddrJit(*raw->harts_[h]);
    };
    hart->env.on_priv_change = [raw = machine.get(), h](PrivMode priv) {
      raw->SyncPrivJit(*raw->harts_[h], priv);
    };
    hart->env.on_code_page_write = code_page_cb;
    hart->env.on_drain_smc = [raw = machine.get(), h]() { raw->DrainPendingSmc(*raw->harts_[h]); };
    // All guest DRAM writes and VirtIO DMA touching compiled code pages eagerly
    // invalidate JIT caches via `on_code_page_write_`, so `fence.i` drains any
    // queued cross-hart SMC pages and serializes the TB (`exec_budget = 0`)
    // without flushing `CodeCache` on every `userret`.

    hart->cpu.pc = entry_pc;
    hart->cpu.priv = PrivMode::MACHINE;
    hart->cpu.mhartid = h;
    hart->cpu.gpr[10] = h;                     // Standard RISC-V boot ABI: `a0 = hartid`.
    hart->cpu.gpr[11] = dtb_addr;              // `a1 = dtb_paddr` (0 in bare-metal mode).
    hart->cpu.gpr[12] = fw_dynamic_info_addr;  // `a2 = fw_dynamic_info` (0 in bare-metal mode).
    hart->cpu.tlb_ptr = hart->tlb.Data();
    hart->cpu.machine_ptr = &hart->env;

    machine->harts_.push_back(std::move(hart));
  }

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

  const Hart& hart0 = *harts_[0];
  gdb_csr_list_.clear();
  for (const GdbCsrEntry& entry : kCandidateCsrs) {
    if (hart0.csrs.DebugRead(entry.addr, hart0.cpu).ok) {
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

void Machine::MarkHartCodePage(Hart& hart, Addr paddr) {
  const uint32_t self_bit = uint32_t{1} << hart.hart_id;
  if ((bus_.CodePageHartMask(paddr) & self_bit) != 0U) {
    return;
  }

  const bool first_marker = bus_.MarkCodePage(paddr, hart.hart_id);
  // Always clear our own SoftTLB `write_tag`s so any prior virtual alias on
  // this hart cannot bypass SMC detection on subsequent stores.
  hart.tlb.InvalidateAllWriteTags();

  if (first_marker && harts_.size() > 1U) {
    // Dekker wait-free shootdown: clear every remote hart's `write_tag` slots
    // across `seq_cst` fences BEFORE `TranslateBlock()` fetches guest bytes.
    ShootdownRemoteWriteTags(hart.hart_id);
  }
}

void Machine::ShootdownRemoteWriteTags(uint32_t self_hart_id) {
  std::atomic_thread_fence(std::memory_order_seq_cst);
  for (const auto& other : harts_) {
    if (other->hart_id != self_hart_id) {
      other->tlb.InvalidateAllWriteTags();
    }
  }
  std::atomic_thread_fence(std::memory_order_seq_cst);
}

void Machine::BroadcastCodePageWrite(uint64_t paddr, int32_t origin_hart_id) {
  const uint64_t page_base = paddr & ~kPageMask;
  const uint32_t mask = bus_.CodePageHartMask(page_base);
  if (mask == 0U) {
    return;
  }

  for (const auto& hart : harts_) {
    if ((mask & (uint32_t{1} << hart->hart_id)) == 0U) {
      continue;
    }

    if (static_cast<int32_t>(hart->hart_id) == origin_hart_id) {
      InvalidateHartCodePage(*hart, page_base);
    } else {
      // Never mutate a remote hart's `TbCache` or `CpuState::exec_budget`;
      // enqueue the physical page for drain on that hart's own thread.
      {
        std::lock_guard<std::mutex> lock(hart->smc_mu);
        hart->pending_smc_pages.push_back(page_base);
      }
      hart->has_pending_smc.store(true, std::memory_order_release);
    }
  }
}

void Machine::DrainPendingSmc(Hart& hart) {
  if (!hart.has_pending_smc.load(std::memory_order_acquire)) {
    return;
  }

  std::vector<uint64_t> pages;
  {
    std::lock_guard<std::mutex> lock(hart.smc_mu);
    pages.swap(hart.pending_smc_pages);
    hart.has_pending_smc.store(false, std::memory_order_release);
  }

  for (uint64_t page_base : pages) {
    InvalidateHartCodePage(hart, page_base);
  }
}

void Machine::InvalidateHartCodePage(Hart& hart, uint64_t paddr) {
  if (hart.jit) {
    (void)hart.jit->tb_cache.InvalidatePhysPage(paddr);
  }

  // Unmark this hart's bit on `paddr` so physical pages freed by the OS and
  // reused for data/stack regain native SoftTLB write fast paths once no hart
  // holds compiled TBs on that page.
  bus_.UnmarkCodePage(paddr, hart.hart_id);
  hart.cpu.exec_budget = 0;
}

void Machine::FlushAllJit(Hart& hart) {
  if (hart.jit) {
    hart.jit->tb_cache.FlushAll();
  }
  bus_.ClearAllCodePages(hart.hart_id);
}

void Machine::FlushVaddrJit(Hart& hart) {
  if (hart.jit) {
    hart.jit->tb_cache.FlushVaddrCache();
  }
}

void Machine::SyncPrivJit(Hart& hart, PrivMode priv) {
  if (hart.jit) {
    hart.jit->tb_cache.SetActivePriv(priv);
    hart.cpu.jump_cache_ptr = hart.jit->tb_cache.JumpCacheData();
  }
}

void Machine::RequestStop(int exit_code) {
  bool expected = false;
  if (stop_requested_.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
    final_exit_code_.store(exit_code, std::memory_order_release);
  }

  // Safe: only zero the calling thread's own `CpuState::exec_budget`.
  if (g_tls_cpu != nullptr) {
    g_tls_cpu->exec_budget = 0;
  }

  if (harts_.size() > 1U) {
    NotifyWakeAll();
  }
}

void Machine::NotifyWakeAll() {
  {
    std::lock_guard<std::mutex> lock(wake_mu_);
  }
  wake_cv_.notify_all();
}

void Machine::AdvanceClintFromRetired(Hart& hart, uint64_t max_expected_delta) {
  uint64_t delta = 0;
  if (hart.cpu.instret >= hart.last_instret &&
      (hart.cpu.instret - hart.last_instret) <= max_expected_delta) {
    delta = hart.cpu.instret - hart.last_instret;
  } else {
    // Guest wrote `minstret` explicitly during the previous slice; count the
    // instruction itself without letting `clint_` jump or underflow.
    delta = 1ULL;
  }
  hart.last_instret = hart.cpu.instret;
  hart.stats.guest_insns += delta;
  if (harts_.size() > 1U) {
    total_guest_insns_.fetch_add(delta, std::memory_order_relaxed);
  } else {
    total_guest_insns_.store(hart.stats.guest_insns, std::memory_order_relaxed);
  }

  // Scale ticks by `num_harts` so aggregate `mtime` progression stays steady
  // across SMP core counts while still advancing whenever any single hart runs.
  const uint64_t effective_insns_per_tick = insns_per_tick_ * static_cast<uint64_t>(harts_.size());
  const uint64_t total = hart.tick_remainder + delta;
  const uint64_t ticks = total / effective_insns_per_tick;
  hart.tick_remainder = total % effective_insns_per_tick;
  if (ticks > 0ULL) {
    clint_.AdvanceTicks(ticks);
  }
}

void Machine::SyncIrqLines(Hart& hart) {
  hart.csrs.SetIrqBits(csr::kIrqMtip, clint_.MtipPending(hart.hart_id));
  hart.csrs.SetIrqBits(csr::kIrqMsip, clint_.MsipPending(hart.hart_id));
  hart.csrs.SetIrqBits(csr::kIrqMeip, plic_.MeipPending(hart.hart_id));
  hart.csrs.SetIrqBits(csr::kIrqSeip, plic_.SeipPending(hart.hart_id));
}

bool Machine::DeliverPendingIrq(Hart& hart) {
  const auto irq = CheckPendingInterrupt(hart.cpu, hart.csrs);
  if (!irq.has_value()) {
    return false;
  }

  hart.env.wfi_requested = false;
  if (trace_irq_) {
    logger_->info("[irq] hart={} deliver code={} priv={} pc=0x{:x}", hart.hart_id, irq->code,
                  PrivModeName(hart.cpu.priv), hart.cpu.pc);
  }

  const PrivMode old_priv = hart.cpu.priv;
  const uint64_t old_trans = hart.csrs.Mstatus() & csr::kMstatusTranslationMask;
  TakeTrap(hart.cpu, hart.csrs, *irq);
  const uint64_t new_trans = hart.csrs.Mstatus() & csr::kMstatusTranslationMask;
  if (hart.cpu.priv != old_priv || new_trans != old_trans) {
    hart.mmu.SyncActiveTlb(hart.cpu, hart.csrs);
    if (hart.cpu.priv != old_priv) {
      SyncPrivJit(hart, hart.cpu.priv);
    }
  }
  return true;
}

bool Machine::PollStdin(int timeout_ms, bool tty_active) {
  if (!cfg_.enable_stdin || stdin_eof_.load(std::memory_order_acquire)) {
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
    stdin_eof_.store(true, std::memory_order_release);
    return false;
  }

  if ((pfd.revents & (POLLIN | POLLHUP)) == 0) {
    return false;
  }

  uint8_t buf[64];
  const ssize_t n = ::read(STDIN_FILENO, buf, sizeof(buf));
  if (n == 0) {
    stdin_eof_.store(true, std::memory_order_release);
    return false;
  }
  if (n < 0) {
    if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) {
      return false;
    }
    stdin_eof_.store(true, std::memory_order_release);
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

bool Machine::HandleWfiIdleSingleHart(Hart& hart, bool tty_active) {
  // Per RISC-V Privileged Spec §3.3.3, any locally-enabled interrupt wakes WFI
  // even when global `mstatus.MIE` / `sstatus.SIE` is cleared.
  if ((hart.csrs.EffectiveMip() & hart.csrs.Mie()) != 0ULL) {
    hart.env.wfi_requested = false;
    return true;
  }

  uint64_t next_timer = std::numeric_limits<uint64_t>::max();
  const uint64_t now = clint_.Mtime();
  if ((hart.csrs.Mie() & csr::kIrqMtip) != 0ULL) {
    const uint64_t cmp = clint_.Mtimecmp(0U);
    // In wall-clock mode, `mtime` can cross `mtimecmp` between `SyncIrqLines`
    // and this check; wake immediately instead of treating the timer as absent.
    if (cmp <= now) {
      SyncIrqLines(hart);
      hart.env.wfi_requested = false;
      return true;
    }
    next_timer = std::min(next_timer, cmp);
  }
  if (isa_.Has(IsaExt::SSTC) && (hart.csrs.Menvcfg() & csr::kMenvcfgStce) != 0ULL &&
      (hart.csrs.Mie() & csr::kIrqStip) != 0ULL) {
    const uint64_t cmp = hart.csrs.Stimecmp();
    if (cmp <= now) {
      SyncIrqLines(hart);
      hart.env.wfi_requested = false;
      return true;
    }
    next_timer = std::min(next_timer, cmp);
  }

  if (gdb_stub_ != nullptr && gdb_stub_->PollRunning()) {
    // Handle any already-buffered `Ctrl-C` (`0x03`) or pending client accept
    // before sleeping inside `poll()`.
    gdb_wfi_interrupted_ = true;
    hart.env.wfi_requested = false;
    return true;
  }

  const bool can_poll_stdin = cfg_.enable_stdin && !stdin_eof_.load(std::memory_order_acquire);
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
            hart.env.wfi_requested = false;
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

    SyncIrqLines(hart);
    if ((hart.csrs.EffectiveMip() & hart.csrs.Mie()) != 0ULL) {
      hart.env.wfi_requested = false;
      return true;
    }
  }

  if (next_timer != std::numeric_limits<uint64_t>::max()) {
    if (clint_.WallClockEnabled()) {
      // Wait for real wall-clock deadline (in small slices so stdin/GDB remain responsive).
      const uint64_t cur = clint_.Mtime();
      if (next_timer > cur) {
        const uint64_t sleep_us = ComputeWallWfiWaitUs(next_timer - cur, clint_.WallClockHz());
        std::this_thread::sleep_for(std::chrono::microseconds(sleep_us));
      }
      SyncIrqLines(hart);
      if ((hart.csrs.EffectiveMip() & hart.csrs.Mie()) != 0ULL) {
        hart.env.wfi_requested = false;
      }
    } else {
      clint_.AdvanceTo(next_timer);
      hart.env.wfi_requested = false;
    }
  }

  return true;
}

bool Machine::HandleWfiIdleMultiHart(Hart& hart, bool tty_active) {
  SyncIrqLines(hart);
  if (stop_requested_.load(std::memory_order_acquire) || g_sigint_received != 0) {
    hart.env.wfi_requested = false;
    return false;
  }

  if ((hart.csrs.EffectiveMip() & hart.csrs.Mie()) != 0ULL) {
    hart.env.wfi_requested = false;
    return true;
  }

  const uint64_t mie = hart.csrs.Mie();
  uint64_t next_timer = std::numeric_limits<uint64_t>::max();
  const uint64_t now = clint_.Mtime();
  if ((mie & csr::kIrqMtip) != 0ULL) {
    const uint64_t cmp = clint_.Mtimecmp(hart.hart_id);
    if (cmp <= now) {
      SyncIrqLines(hart);
      hart.env.wfi_requested = false;
      return true;
    }
    next_timer = std::min(next_timer, cmp);
  }
  if (isa_.Has(IsaExt::SSTC) && (hart.csrs.Menvcfg() & csr::kMenvcfgStce) != 0ULL &&
      (mie & csr::kIrqStip) != 0ULL) {
    const uint64_t cmp = hart.csrs.Stimecmp();
    if (cmp <= now) {
      SyncIrqLines(hart);
      hart.env.wfi_requested = false;
      return true;
    }
    next_timer = std::min(next_timer, cmp);
  }

  const bool can_poll_stdin = cfg_.enable_stdin && !stdin_eof_.load(std::memory_order_acquire);
  auto has_enabled_wake = [&]() {
    if (stop_requested_.load(std::memory_order_acquire) || g_sigint_received != 0) {
      return true;
    }
    if (((mie & csr::kIrqMsip) != 0ULL) && clint_.MsipPending(hart.hart_id)) {
      return true;
    }
    if (((mie & csr::kIrqMtip) != 0ULL) && clint_.MtipPending(hart.hart_id)) {
      return true;
    }
    if (((mie & csr::kIrqMeip) != 0ULL) && plic_.MeipPending(hart.hart_id)) {
      return true;
    }
    if (((mie & csr::kIrqSeip) != 0ULL) && plic_.SeipPending(hart.hart_id)) {
      return true;
    }
    if (next_timer != std::numeric_limits<uint64_t>::max() && clint_.Mtime() >= next_timer) {
      return true;
    }
    return false;
  };

  bool poll_stdin_now = false;
  int stdin_timeout_ms = 0;

  {
    std::unique_lock<std::mutex> lock(wake_mu_);
    hart_next_timer_[hart.hart_id] = next_timer;
    ++sleeping_harts_;

    if (!has_enabled_wake()) {
      if (sleeping_harts_ == harts_.size()) {
        // Every hart is simultaneously parked in `WFI`: compute the earliest
        // pending timer across all harts.
        uint64_t min_timer = std::numeric_limits<uint64_t>::max();
        for (size_t i = 0; i < harts_.size(); ++i) {
          min_timer = std::min(min_timer, hart_next_timer_[i]);
        }

        if (hart.hart_id == 0U && can_poll_stdin) {
          // Let Hart 0 briefly poll stdin outside `wake_mu_` before advancing
          // `mtime`, keeping interactive console latency crisp when all harts idle.
          poll_stdin_now = true;
          stdin_timeout_ms = (min_timer == std::numeric_limits<uint64_t>::max()) ? 10 : 2;
        } else if (min_timer != std::numeric_limits<uint64_t>::max() &&
                   !clint_.WallClockEnabled()) {
          clint_.AdvanceTo(min_timer);
          wake_cv_.notify_all();
        } else if (min_timer != std::numeric_limits<uint64_t>::max()) {
          // Wall-clock mode: wait precisely for the earliest timer deadline or
          // an IPI/PLIC wakeup without warping `mtime` ahead.
          const uint64_t cur = clint_.Mtime();
          const uint64_t ticks_left = (min_timer > cur) ? (min_timer - cur) : 0ULL;
          const uint64_t wait_us = ComputeWallWfiWaitUs(ticks_left, clint_.WallClockHz());
          wake_cv_.wait_for(lock, std::chrono::microseconds(wait_us), has_enabled_wake);
        } else if (!can_poll_stdin) {
          --sleeping_harts_;
          hart_next_timer_[hart.hart_id] = std::numeric_limits<uint64_t>::max();
          lock.unlock();
          logger_->warn("All harts executed WFI with no enabled timers or stdin source; halting");
          RequestStop(0);
          return false;
        } else {
          wake_cv_.wait_for(lock, std::chrono::milliseconds(10), has_enabled_wake);
        }
      } else {
        // At least one sibling hart is actively running and advancing `mtime`;
        // wait quietly for an IPI, PLIC IRQ, timer match, or shutdown signal.
        wake_cv_.wait_for(lock, std::chrono::milliseconds(2), has_enabled_wake);
      }
    }

    --sleeping_harts_;
    hart_next_timer_[hart.hart_id] = std::numeric_limits<uint64_t>::max();
  }

  if (poll_stdin_now) {
    if (PollStdin(stdin_timeout_ms, tty_active)) {
      RequestStop(0);
      return false;
    }

    // If all sibling harts are still asleep after our stdin poll and a timer
    // is armed, advance `mtime` now so idle timers never stall.
    std::lock_guard<std::mutex> lock(wake_mu_);
    if (sleeping_harts_ + 1U == harts_.size()) {
      uint64_t min_timer = next_timer;
      for (size_t i = 0; i < harts_.size(); ++i) {
        if (i != hart.hart_id) {
          min_timer = std::min(min_timer, hart_next_timer_[i]);
        }
      }
      if (min_timer != std::numeric_limits<uint64_t>::max() && !clint_.WallClockEnabled()) {
        clint_.AdvanceTo(min_timer);
        wake_cv_.notify_all();
      }
    }
  }

  SyncIrqLines(hart);
  if ((hart.csrs.EffectiveMip() & hart.csrs.Mie()) != 0ULL) {
    hart.env.wfi_requested = false;
  }

  return !stop_requested_.load(std::memory_order_acquire) && g_sigint_received == 0;
}

void Machine::RaiseImmediateTrap(Hart& hart, const TrapCause& trap) {
  if (trace_trap_) {
    logger_->info("[trap] hart={} is_irq={} code={} tval=0x{:x} pc=0x{:x} priv={}", hart.hart_id,
                  trap.is_interrupt, trap.code, trap.tval, hart.cpu.pc,
                  PrivModeName(hart.cpu.priv));
  }

  const PrivMode old_priv = hart.cpu.priv;
  const uint64_t old_trans = hart.csrs.Mstatus() & csr::kMstatusTranslationMask;
  TakeTrap(hart.cpu, hart.csrs, trap);
  const uint64_t new_trans = hart.csrs.Mstatus() & csr::kMstatusTranslationMask;
  if (hart.cpu.priv != old_priv || new_trans != old_trans) {
    hart.mmu.SyncActiveTlb(hart.cpu, hart.csrs);
    if (hart.cpu.priv != old_priv) {
      SyncPrivJit(hart, hart.cpu.priv);
    }
  }
}

void Machine::RunIrInterpStep(Hart& hart, uint32_t max_insns_override) {
  const auto* bps = (hart.hart_id == 0U && !all_breakpoints_.empty()) ? &all_breakpoints_ : nullptr;
  const IrBlock block = hart.translator.TranslateBlock(hart.cpu, hart.csrs, hart.mmu, hart.cpu.pc,
                                                       bps, max_insns_override);
  if (cfg_.dump_ir) {
    logger_->info("[ir] hart={} pc=0x{:x}\n{}", hart.hart_id, block.start_pc, PrintIr(block));
  }
  if (trace_tb_) {
    logger_->info("[tb] hart={} ir-interp pc=0x{:x} priv={} insns={}", hart.hart_id, block.start_pc,
                  PrivModeName(hart.cpu.priv), block.guest_insn_count);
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

  hart.cpu.pc_page_base = hart.cpu.pc & ~kPageMask;
  RunIrBlock(block, hart.cpu, kHooks);

  if (hart.cpu.trap_pending) {
    const TrapCause trap = hart.cpu.pending_trap;
    hart.cpu.trap_pending = false;
    hart.cpu.pending_trap = {};
    RaiseImmediateTrap(hart, trap);
  }
}

bool Machine::StepOneInstruction(Hart& hart, int& exit_code) {
  // Retires exactly one guest instruction via the shared `Translator` IR and
  // `IrInterpreter` without inserting a throwaway 1-insn TB into `TbCache`.
  RunIrInterpStep(hart, /*max_insns_override=*/1U);
  return SyncAfterSlice(hart, 1ULL, exit_code);
}

Result<CompiledTb*> Machine::ResolveTb(Hart& hart, Addr pc) {
  if (CompiledTb* hit = hart.jit->tb_cache.LookupVaddr(pc)) {
    return hit;
  }

  const uint64_t align_mask = isa_.Has(IsaExt::C) ? 1ULL : 3ULL;
  if ((pc & align_mask) != 0ULL) {
    RaiseImmediateTrap(hart,
                       TrapCause::Exception(ExceptionCode::INSTRUCTION_ADDRESS_MISALIGNED, pc));
    return static_cast<CompiledTb*>(nullptr);
  }

  const TranslateResult tr = hart.mmu.Translate(hart.cpu, hart.csrs, pc, AccessType::FETCH);
  if (!tr.ok) {
    RaiseImmediateTrap(hart, tr.fault);
    return static_cast<CompiledTb*>(nullptr);
  }

  if (!bus_.IsPhysMapped(tr.paddr, 2)) {
    RaiseImmediateTrap(hart, TrapCause::Exception(ExceptionCode::INSTRUCTION_ACCESS_FAULT, pc));
    return static_cast<CompiledTb*>(nullptr);
  }

  // CRITICAL SMP ORDERING: mark `tr.paddr` (and shoot down remote `write_tag`s)
  // BEFORE inspecting `lo16` at `0xFFE` or calling `TranslateBlock()`, so a
  // remote hart cannot concurrently turn a 16-bit RVC at `0xFFE` into a 32-bit
  // page-straddling instruction whose second page escapes SMC tracking.
  std::optional<Addr> straddle_paddr2;
  auto mark_and_check_straddle = [&]() -> bool {
    straddle_paddr2.reset();
    MarkHartCodePage(hart, tr.paddr);
    if ((pc & kPageMask) == kStraddlePageOffset) {
      uint64_t lo16 = 0;
      if (!bus_.ReadPhys(tr.paddr, 2, lo16)) {
        RaiseImmediateTrap(hart, TrapCause::Exception(ExceptionCode::INSTRUCTION_ACCESS_FAULT, pc));
        return false;
      }
      if ((lo16 & 0x3ULL) == 0x3ULL) {
        const TranslateResult tr2 =
            hart.mmu.Translate(hart.cpu, hart.csrs, pc + 2ULL, AccessType::FETCH);
        if (!tr2.ok) {
          RaiseImmediateTrap(hart, tr2.fault);
          return false;
        }
        if (!bus_.IsPhysMapped(tr2.paddr, 2)) {
          RaiseImmediateTrap(
              hart, TrapCause::Exception(ExceptionCode::INSTRUCTION_ACCESS_FAULT, pc + 2ULL));
          return false;
        }
        straddle_paddr2 = tr2.paddr;
        MarkHartCodePage(hart, *straddle_paddr2);
      }
    }
    return true;
  };

  if ((pc & kPageMask) == kStraddlePageOffset) {
    if (!mark_and_check_straddle()) {
      return static_cast<CompiledTb*>(nullptr);
    }
  }

  const bool has_bps = (hart.hart_id == 0U && !all_breakpoints_.empty());
  const bool pcrel = !has_bps && (hart.cpu.priv == PrivMode::USER) &&
                     ((hart.csrs.Satp() >> csr::kSatpModeShift) != 0ULL) &&
                     ((pc & kPageMask) != kStraddlePageOffset);

  const TbKey key{tr.paddr, hart.cpu.priv, BuildTbFlags(hart.csrs, hart.cpu, pc, pcrel)};
  if (CompiledTb* phys_hit = hart.jit->tb_cache.LookupPhys(key)) {
    if (pcrel || phys_hit->start_pc == pc) {
      hart.jit->tb_cache.BindVaddr(pc, *phys_hit);
      return phys_hit;
    }
  }

  if ((pc & kPageMask) != kStraddlePageOffset) {
    MarkHartCodePage(hart, tr.paddr);
  }

  const auto* bps = has_bps ? &all_breakpoints_ : nullptr;
  IrBlock block = hart.translator.TranslateBlock(hart.cpu, hart.csrs, hart.mmu, pc, bps, 0U, pcrel);
  if (cfg_.dump_ir) {
    logger_->info("[ir] hart={} pc=0x{:x}\n{}", hart.hart_id, pc, PrintIr(block));
  }

  auto compiled_res = hart.jit->backend.Compile(block, hart.jit->code_cache);
  if (!compiled_res.IsOk()) {
    return compiled_res.GetStatus();
  }
  CompiledTb compiled = compiled_res.Value();
  if (compiled.entry == nullptr) {
    // `CodeCache` is full: flushing clears this hart's code-page bits, so we
    // MUST re-mark the page(s) and re-translate fresh IR after the flush rather
    // than compiling stale pre-flush guest bytes.
    FlushAllJit(hart);
    if (!mark_and_check_straddle()) {
      return static_cast<CompiledTb*>(nullptr);
    }
    block = hart.translator.TranslateBlock(hart.cpu, hart.csrs, hart.mmu, pc, bps, 0U, pcrel);
    compiled_res = hart.jit->backend.Compile(block, hart.jit->code_cache);
    if (!compiled_res.IsOk()) {
      return compiled_res.GetStatus();
    }
    compiled = compiled_res.Value();
    if (compiled.entry == nullptr) {
      return Status::Error(ErrorCode::JIT_ERROR,
                           "Machine::ResolveTb: ARM64 CodeCache too small for single TB");
    }
  }

  ++hart.stats.tbs_compiled;
  if (cfg_.dump_asm) {
    auto asm_res = Disassembler::DisassembleArm64(static_cast<const uint8_t*>(compiled.entry),
                                                  compiled.code_size,
                                                  reinterpret_cast<uint64_t>(compiled.entry));
    if (!asm_res.IsOk()) {
      return asm_res.GetStatus();
    }
    logger_->info("[asm] hart={} pc=0x{:x}\n{}", hart.hart_id, pc, asm_res.Value());
  }

  return hart.jit->tb_cache.Insert(key, pc, compiled, straddle_paddr2.value_or(kInvalidPhysPage));
}

Status Machine::RunJitSlice(Hart& hart, uint64_t slice_budget) {
  const uint64_t capped_budget =
      std::min<uint64_t>(slice_budget, static_cast<uint64_t>(std::numeric_limits<int64_t>::max()));
  hart.cpu.exec_budget = static_cast<int64_t>(capped_budget);
  CompiledTb* next_tb = nullptr;

  for (uint32_t hop = 0; hop < kMaxJitHopsPerSlice; ++hop) {
    if (g_sigint_received != 0 || stop_requested_.load(std::memory_order_acquire)) {
      break;
    }

    if (hart.has_pending_smc.load(std::memory_order_acquire)) {
      DrainPendingSmc(hart);
      next_tb = nullptr;
      if (hart.cpu.exec_budget <= 0) {
        break;
      }
    }

    if (hart.hart_id == 0U && !all_breakpoints_.empty() && all_breakpoints_.contains(hart.cpu.pc)) {
      gdb_hit_bp_ = true;
      break;
    }

    CompiledTb* tb = next_tb;
    next_tb = nullptr;
    if (tb == nullptr) {
      auto tb_res = ResolveTb(hart, hart.cpu.pc);
      if (!tb_res.IsOk()) {
        return tb_res.GetStatus();
      }
      tb = tb_res.Value();
    }
    if (tb == nullptr) {
      break;
    }

    if (trace_tb_) {
      logger_->info("[tb] hart={} jit pc=0x{:x} priv={} insns={}", hart.hart_id, hart.cpu.pc,
                    PrivModeName(hart.cpu.priv), tb->guest_insns);
    }

    const uint64_t flush_gen = hart.jit->tb_cache.FlushCount();
    const uint64_t vflush_gen = hart.jit->tb_cache.VaddrFlushCount();
    const uint64_t page_inv_gen = hart.jit->tb_cache.PageInvalidationCount();
    // Anchor PC-relative TBs on the current 4 KiB virtual page base before entry.
    hart.cpu.pc_page_base = hart.cpu.pc & ~kPageMask;
    const Status enter_st = hart.jit->trampoline.Enter(hart.cpu, tb->entry);
    if (!enter_st.IsOk()) {
      return enter_st;
    }

    if (hart.cpu.trap_pending) {
      const TrapCause trap = hart.cpu.pending_trap;
      hart.cpu.trap_pending = false;
      hart.cpu.pending_trap = {};
      RaiseImmediateTrap(hart, trap);
      break;
    }

    if (hart.cpu.exit_reason == static_cast<uint64_t>(JitExitReason::DIRECT_UNCHAINED) &&
        hart.cpu.exit_slot_addr != 0ULL) {
      // Stop before fetching/translating `next_pc` when the slice budget is
      // already exhausted so `max_insns`, `tohost`, and pending interrupts run
      // before any speculative fault can fire on `next_pc`.
      if (hart.cpu.exec_budget <= 0) {
        break;
      }

      if (hart.hart_id == 0U && !all_breakpoints_.empty() &&
          all_breakpoints_.contains(hart.cpu.next_pc)) {
        // Never compile, cache, or direct-chain a TB starting at a breakpoint PC;
        // return cleanly to the dispatcher so the breakpoint fires before execution.
        gdb_hit_bp_ = true;
        break;
      }

      void* const exit_slot = reinterpret_cast<void*>(hart.cpu.exit_slot_addr);
      CompiledTb* owner_tb = nullptr;
      uint8_t owner_slot = 0;

      if (hart.jit->tb_cache.FlushCount() == flush_gen &&
          hart.jit->tb_cache.VaddrFlushCount() == vflush_gen &&
          hart.jit->tb_cache.PageInvalidationCount() == page_inv_gen) {
        const auto owner = hart.jit->tb_cache.LookupPatchOwner(exit_slot);
        owner_tb = owner.first;
        owner_slot = owner.second;
      }

      auto target_res = ResolveTb(hart, hart.cpu.next_pc);
      if (!target_res.IsOk()) {
        return target_res.GetStatus();
      }
      CompiledTb* const target_tb = target_res.Value();
      if (target_tb == nullptr) {
        break;
      }

      // Guard against stale `owner_tb` if `trampoline.Enter` or `ResolveTb`
      // triggered a `CodeCache` / `TbCache` flush or page invalidation.
      // Never direct-chain between a PC-relative TB and a non-PC-relative TB
      // (e.g., a `0x...FFE` straddle TB) or across distinct physical pages for
      // PC-relative TBs so same-page chains stay valid across ASLR mappings.
      if (owner_tb != nullptr && !owner_tb->invalidated && !target_tb->invalidated &&
          owner_tb->pcrel == target_tb->pcrel &&
          (!owner_tb->pcrel || owner_tb->phys_page0 == target_tb->phys_page0) &&
          hart.jit->tb_cache.FlushCount() == flush_gen &&
          hart.jit->tb_cache.VaddrFlushCount() == vflush_gen &&
          hart.jit->tb_cache.PageInvalidationCount() == page_inv_gen) {
        const bool cross_page =
            owner_tb->pcrel
                ? (owner_tb->phys_page0 != target_tb->phys_page0)
                : (((owner_tb->start_pc & ~kPageMask) != (target_tb->start_pc & ~kPageMask)) ||
                   ((owner_tb->start_pc & kPageMask) == kStraddlePageOffset) ||
                   ((target_tb->start_pc & kPageMask) == kStraddlePageOffset));

        // Defer direct-branch patching so one-shot cold edges during Linux boot
        // never pay `MAP_JIT` W^X toggles, `sys_icache_invalidate`, and patch
        // tracking overhead. Same-page edges chain on hit >= 2; cross-page edges
        // chain on hit >= 4 within the same vaddr epoch.
        const uintptr_t slot_val = reinterpret_cast<uintptr_t>(exit_slot);
        const size_t hot_idx = static_cast<size_t>(
            (((slot_val >> 2) * 0x9e3779b97f4a7c15ULL) >> 52) & JitState::kEdgeHotMask);
        auto& hot = hart.jit->edge_hot[hot_idx];
        const bool epoch_match = (hot.slot_addr == slot_val && hot.flush_gen == flush_gen &&
                                  (!cross_page || hot.vflush_gen == vflush_gen));
        if (epoch_match) {
          ++hot.hits;
        } else {
          hot = {slot_val, flush_gen, vflush_gen, 1U};
        }

        const uint32_t threshold = cross_page ? 4U : 2U;
        if (hot.hits >= threshold) {
          const Status chain_st = hart.jit->tb_cache.Chain(*owner_tb, owner_slot, *target_tb);
          if (!chain_st.IsOk()) {
            return chain_st;
          }
        }
      }

      if (hart.cpu.exec_budget <= 0) {
        break;
      }
      if (hart.jit->tb_cache.FlushCount() == flush_gen &&
          hart.jit->tb_cache.VaddrFlushCount() == vflush_gen &&
          hart.jit->tb_cache.PageInvalidationCount() == page_inv_gen && !target_tb->invalidated &&
          hart.cpu.pc == hart.cpu.next_pc) {
        next_tb = target_tb;
      }
      continue;
    }

    if (hart.cpu.exit_reason == static_cast<uint64_t>(JitExitReason::INDIRECT_MISS) &&
        hart.cpu.exec_budget > 0) {
      if (hart.hart_id == 0U && !all_breakpoints_.empty() &&
          all_breakpoints_.contains(hart.cpu.pc)) {
        gdb_hit_bp_ = true;
        break;
      }
      auto target_res = ResolveTb(hart, hart.cpu.pc);
      if (!target_res.IsOk()) {
        return target_res.GetStatus();
      }
      CompiledTb* const target_tb = target_res.Value();
      if (target_tb == nullptr) {
        break;
      }
      // Refresh the inline `JumpCache` slot even when `ResolveTb` hit
      // `vaddr_slots` after a prior direct-mapped `JumpCache` collision.
      hart.jit->tb_cache.UpdateJumpCache(hart.cpu.pc, *target_tb);
      if (hart.cpu.exec_budget > 0 && !target_tb->invalidated) {
        next_tb = target_tb;
      }
      continue;
    }

    // `BudgetExpired` (including serializing helpers that set `exec_budget = 0`).
    break;
  }

  return Status::Ok();
}

bool Machine::SyncAfterSlice(Hart& hart, uint64_t max_expected_delta, int& exit_code) {
  hart.stats.tlb_hits = hart.cpu.tlb_hits;
  hart.stats.indirect_cache_hits = hart.cpu.indirect_cache_hits;
  AdvanceClintFromRetired(hart, max_expected_delta);

  if (stop_requested_.load(std::memory_order_acquire)) {
    exit_code = final_exit_code_.load(std::memory_order_acquire);
    return true;
  }

  if (cfg_.enable_htif && tohost_addr_.has_value()) {
    if (uint8_t* ptr = bus_.DramHostPtr(*tohost_addr_, sizeof(uint64_t))) {
      uint64_t tohost = 0;
      if ((reinterpret_cast<uintptr_t>(ptr) & 7ULL) == 0ULL) {
        tohost = std::atomic_ref<uint64_t>(*reinterpret_cast<uint64_t*>(ptr))
                     .load(std::memory_order_acquire);
      } else {
        std::memcpy(&tohost, ptr, sizeof(tohost));
      }
      if (tohost != 0ULL) {
        int code = 0;
        if (tohost != 1ULL) {
          const int raw_code = static_cast<int>(tohost >> 1);
          code = (raw_code != 0) ? raw_code : 1;
        }
        RequestStop(code);
        exit_code = final_exit_code_.load(std::memory_order_acquire);
        return true;
      }
    }
  }

  if (cfg_.max_insns > 0ULL &&
      total_guest_insns_.load(std::memory_order_relaxed) >= cfg_.max_insns) {
    RequestStop(0);
    exit_code = final_exit_code_.load(std::memory_order_acquire);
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

Status Machine::RunHartLoop(Hart& hart, bool is_primary, bool tty_active) {
  CurrentHartGuard hart_guard(hart.hart_id, &hart.cpu);

  int exit_code = 0;
  const uint64_t base_slice_budget =
      (cfg_.enable_htif && tohost_addr_.has_value()) ? kHtifSliceBudget : kDefaultSliceBudget;

  bool gdb_stopped = (is_primary && gdb_stub_ != nullptr && cfg_.gdb_wait);
  GdbStopReason gdb_stop_reason = GdbStopReason::TRAP;
  if (is_primary) {
    next_gdb_poll_insns_ = hart.stats.guest_insns + kGdbPollInsnInterval;
  }

  for (;;) {
    if (g_sigint_received != 0) {
      RequestStop(0);
      break;
    }

    if (stop_requested_.load(std::memory_order_acquire)) {
      break;
    }

    DrainPendingSmc(hart);

    if (is_primary && gdb_stub_ != nullptr) {
      if (gdb_wfi_interrupted_) {
        gdb_wfi_interrupted_ = false;
        gdb_stopped = true;
        gdb_stop_reason = GdbStopReason::INTERRUPT;
      } else if (!gdb_stopped && hart.stats.guest_insns >= next_gdb_poll_insns_) {
        next_gdb_poll_insns_ = hart.stats.guest_insns + kGdbPollInsnInterval;
        if (gdb_stub_->PollRunning()) {
          gdb_stopped = true;
          gdb_stop_reason = GdbStopReason::INTERRUPT;
          hart.env.wfi_requested = false;
        }
      }

      if (gdb_stopped) {
        const GdbAction action = gdb_stub_->ServeUntilResume(
            gdb_stop_reason, exit_code, []() { return g_sigint_received != 0; });
        if (action == GdbAction::KILL) {
          RequestStop(0);
          break;
        }
        if (action == GdbAction::DETACH) {
          gdb_stopped = false;
          next_gdb_poll_insns_ = hart.stats.guest_insns + kGdbPollInsnInterval;
          continue;
        }
        if (action == GdbAction::STEP) {
          SyncIrqLines(hart);
          if (DeliverPendingIrq(hart)) {
            gdb_stop_reason = GdbStopReason::TRAP;
            continue;
          }
          hart.env.wfi_requested = false;
          if (StepOneInstruction(hart, exit_code)) {
            gdb_stub_->NotifyExit(exit_code);
            break;
          }
          gdb_stop_reason = GdbStopReason::TRAP;
          continue;
        }
        if (action == GdbAction::CONTINUE) {
          // When resuming directly on an active breakpoint without prior removal,
          // step over instruction #0 once before re-entering full-speed execution.
          if (!all_breakpoints_.empty() && all_breakpoints_.contains(hart.cpu.pc)) {
            hart.env.wfi_requested = false;
            if (StepOneInstruction(hart, exit_code)) {
              gdb_stub_->NotifyExit(exit_code);
              break;
            }
          }
          gdb_stopped = false;
          next_gdb_poll_insns_ = hart.stats.guest_insns + kGdbPollInsnInterval;
        }
      }
    }

    // Also poll stdin when Hart 0 wakes briefly from `WFI` while sibling harts
    // remain active so UART RX input and `Ctrl-A x` are never starved.
    if (is_primary && cfg_.enable_stdin && !stdin_eof_.load(std::memory_order_acquire) &&
        (hart.env.wfi_requested || hart.stats.guest_insns >= next_stdin_poll_insns_)) {
      if (hart.stats.guest_insns >= next_stdin_poll_insns_) {
        next_stdin_poll_insns_ = hart.stats.guest_insns + kStdinPollInsnInterval;
      }
      if (PollStdin(/*timeout_ms=*/0, tty_active)) {
        RequestStop(0);
        break;
      }
    }

    SyncIrqLines(hart);
    (void)DeliverPendingIrq(hart);

    if (is_primary && gdb_stub_ != nullptr && !all_breakpoints_.empty() &&
        all_breakpoints_.contains(hart.cpu.pc)) {
      gdb_stopped = true;
      gdb_stop_reason = BreakpointStopReason(hart.cpu.pc);
      continue;
    }

    if (hart.env.wfi_requested) {
      const bool keep_running = (harts_.size() == 1U) ? HandleWfiIdleSingleHart(hart, tty_active)
                                                      : HandleWfiIdleMultiHart(hart, tty_active);
      if (!keep_running) {
        if (harts_.size() == 1U) {
          RequestStop(0);
        }
        break;
      }
      continue;
    }

    uint64_t slice_budget = base_slice_budget;
    if (cfg_.max_insns > 0ULL) {
      const uint64_t retired = total_guest_insns_.load(std::memory_order_relaxed);
      if (retired >= cfg_.max_insns) {
        RequestStop(0);
        break;
      }
      slice_budget = std::min(slice_budget, cfg_.max_insns - retired);
    }

    if (cfg_.exec_mode == MachineConfig::ExecMode::JIT) {
      if (is_primary) {
        gdb_hit_bp_ = false;
      }
      const Status slice_st = RunJitSlice(hart, slice_budget);
      if (!slice_st.IsOk()) {
        RequestStop(1);
        return slice_st;
      }

      // One JIT slice may execute up to `slice_budget + max_tb_insns` instructions
      // before the target TB's entry `cmp x20, #0; b.le` check fires.
      if (SyncAfterSlice(hart, slice_budget + hart.translator.MaxTbInsns(), exit_code)) {
        if (is_primary && gdb_stub_ != nullptr) {
          gdb_stub_->NotifyExit(exit_code);
        }
        break;
      }

      if (is_primary && gdb_hit_bp_) {
        gdb_hit_bp_ = false;
        gdb_stopped = true;
        gdb_stop_reason = BreakpointStopReason(hart.cpu.pc);
      }
    } else {
      RunIrInterpStep(hart);
      if (SyncAfterSlice(hart, hart.translator.MaxTbInsns(), exit_code)) {
        if (is_primary && gdb_stub_ != nullptr) {
          gdb_stub_->NotifyExit(exit_code);
        }
        break;
      }
    }
  }

  return Status::Ok();
}

Result<int> Machine::Run() {
  g_sigint_received = 0;
  stop_requested_.store(false, std::memory_order_release);
  final_exit_code_.store(0, std::memory_order_release);
  total_guest_insns_.store(0, std::memory_order_relaxed);
  has_worker_error_.store(false, std::memory_order_release);
  worker_error_ = Status::Ok();
  stdin_eof_.store(false, std::memory_order_release);
  next_stdin_poll_insns_ = 0;
  sleeping_harts_ = 0;
  hart_next_timer_.fill(std::numeric_limits<uint64_t>::max());

  RawTerminalGuard tty_guard(cfg_.enable_stdin);
  const auto t_start = std::chrono::steady_clock::now();

  Status primary_st = Status::Ok();
  if (harts_.size() == 1U) {
    primary_st = RunHartLoop(*harts_[0], /*is_primary=*/true, tty_guard.Active());
  } else {
    std::vector<std::thread> workers;
    workers.reserve(harts_.size() - 1U);
    for (size_t h = 1; h < harts_.size(); ++h) {
      workers.emplace_back([this, h]() {
        const Status st = RunHartLoop(*harts_[h], /*is_primary=*/false, /*tty_active=*/false);
        if (!st.IsOk()) {
          std::lock_guard<std::mutex> lock(worker_error_mu_);
          if (!has_worker_error_.load(std::memory_order_relaxed)) {
            worker_error_ = st;
            has_worker_error_.store(true, std::memory_order_release);
          }
          RequestStop(1);
        }
      });
    }

    primary_st = RunHartLoop(*harts_[0], /*is_primary=*/true, tty_guard.Active());

    // Ensure all worker threads observe termination and wake from WFI cleanly.
    RequestStop(final_exit_code_.load(std::memory_order_acquire));
    for (std::thread& worker : workers) {
      if (worker.joinable()) {
        worker.join();
      }
    }
  }

  const auto t_end = std::chrono::steady_clock::now();
  wall_seconds_ = std::chrono::duration<double>(t_end - t_start).count();

  // Aggregate execution statistics across all harts.
  stats_ = ExecStats{};
  for (const auto& hart : harts_) {
    stats_.guest_insns += hart->stats.guest_insns;
    stats_.tbs_compiled += hart->stats.tbs_compiled;
    stats_.tlb_hits += hart->stats.tlb_hits;
    stats_.tlb_misses += hart->stats.tlb_misses;
    stats_.direct_chain_hits += hart->stats.direct_chain_hits;
    stats_.indirect_cache_hits += hart->stats.indirect_cache_hits;
    stats_.code_cache_flushes += hart->stats.code_cache_flushes;
    stats_.page_invalidations += hart->stats.page_invalidations;
  }

  if (cfg_.print_stats) {
    PrintStatsSummary();
  }

  if (!primary_st.IsOk()) {
    return primary_st;
  }
  if (has_worker_error_.load(std::memory_order_acquire)) {
    return worker_error_;
  }

  return final_exit_code_.load(std::memory_order_acquire);
}

}  // namespace prism
