// =============================================================================
// machine/machine.cpp — Full-System Multi-Hart RISC-V Machine Orchestrator
// =============================================================================

#include "machine/machine.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <utility>

#include <fmt/format.h>
#include <spdlog/logger.h>
#include <spdlog/sinks/stdout_color_sinks.h>

#include "core/csr.hpp"
#include "core/trap.hpp"
#include "debug/gdb_stub.hpp"
#include "debug/gdb_target.hpp"
#include "devices/virtio_console.hpp"
#include "devices/virtio_mmio.hpp"
#include "devices/virtio_net.hpp"
#include "io/io_event_loop.hpp"
#include "jit/shared_tb_store.hpp"
#include "machine/execution_engine.hpp"
#include "machine/gdb_adapter.hpp"
#include "machine/hart_context.hpp"
#include "machine/host_console.hpp"
#include "machine/smp_coordinator.hpp"
#include "machine/virt_board.hpp"
#include "net/user_net_backend.hpp"

namespace prism {
namespace {

constexpr uint64_t kDefaultSliceBudget = 4096ULL;
constexpr uint64_t kHtifSliceBudget = 256ULL;

}  // namespace

Machine::Machine(const MachineConfig& cfg, const IsaConfig& isa)
    : cfg_(cfg),
      logger_(std::make_shared<spdlog::logger>(
          "prism-rv", std::make_shared<spdlog::sinks::stderr_color_sink_mt>())),
      isa_(isa),
      helpers_(MakeDefaultRuntimeHelpers()),
      console_(std::make_unique<HostConsole>(cfg.enable_stdin)),
      insns_per_tick_(std::max<uint64_t>(1ULL, cfg.insns_per_tick)) {}

Machine::~Machine() {
  // Shut down `VirtBoard`'s async VirtIO worker pool strictly BEFORE `smp_`,
  // `harts_`, and `shared_tb_store_` are destroyed so background workers cannot
  // invoke `on_dma_code_page_write` or `on_irq_wake` on destroyed members.
  if (board_ != nullptr) {
    board_->ShutdownAsyncIo();
  }
}

Result<std::unique_ptr<Machine>> Machine::Create(const MachineConfig& cfg) {
  // 1. Validate CLI / embedding configuration before allocating any hardware.
  if (cfg.kernel_path.empty()) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "MachineConfig::kernel_path must not be empty");
  }

  if (cfg.num_harts == 0U || cfg.num_harts > kMaxHarts) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                          "MachineConfig::num_harts must be in range 1..{} (got {})", kMaxHarts,
                          cfg.num_harts);
  }

  if (cfg.bios_path.empty() && !cfg.initrd_path.empty()) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "Machine: --initrd requires --bios (OpenSBI firmware)");
  }

  if (cfg.bios_path.empty() && !cfg.dtb_dump_path.empty()) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "Machine: --dtb-dump requires --bios (OpenSBI firmware)");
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

  std::unique_ptr<Machine> machine(new Machine(cfg, isa_res.Value()));
  machine->logger_->set_pattern("%v");
  machine->ConfigureTracing();

  // 2. Optionally initialize user-mode networking (`libslirp` NAT + eager `hostfwd` bind).
  if (cfg.net_mode == MachineConfig::NetMode::USER) {
    UserNetConfig net_cfg{};
    net_cfg.hostfwd_rules = cfg.hostfwd_rules;
    auto net_res = UserNetBackend::Create(net_cfg);
    if (!net_res.IsOk()) {
      return net_res.GetStatus();
    }
    machine->user_net_ = std::move(net_res).Value();
  }

  // 3. Assemble the QEMU `virt` board (DRAM, MMIO devices, disk, NIC, and boot images).
  VirtBoardConfig board_cfg{};
  board_cfg.ram_mb = cfg.ram_mb;
  board_cfg.num_harts = cfg.num_harts;
  board_cfg.isa = machine->isa_;
  board_cfg.bios_path = cfg.bios_path;
  board_cfg.kernel_path = cfg.kernel_path;
  board_cfg.initrd_path = cfg.initrd_path;
  board_cfg.cmdline = cfg.cmdline;
  board_cfg.dtb_dump_path = cfg.dtb_dump_path;
  board_cfg.disk_path = cfg.disk_path;
  board_cfg.enable_virtio_rng = cfg.enable_virtio_rng;
  board_cfg.enable_virtio_console = (cfg.console_mode != MachineConfig::ConsoleMode::UART);
  board_cfg.net_backend = machine->user_net_.get();
  board_cfg.shares = cfg.shares;
  board_cfg.uart_tx_callback = cfg.uart_tx_callback;
  board_cfg.on_poweroff = [raw = machine.get()](int exit_code) {
    if (raw->smp_ != nullptr) {
      raw->smp_->RequestStop(exit_code);
    }
  };
  board_cfg.on_reset = [raw = machine.get()]() {
    if (raw->smp_ != nullptr) {
      if (raw->cfg_.no_reboot) {
        raw->smp_->RequestStop(0);
      } else {
        raw->smp_->RequestReboot();
      }
    }
  };
  board_cfg.on_dma_code_page_write = [raw = machine.get()](uint64_t paddr) {
    if (raw->smp_ != nullptr) {
      // VirtIO DMA broadcasts with `origin_hart_id = -1`; the initiating hart
      // drains its own SMC queue immediately on return from `HelperStoreSlow`.
      raw->smp_->BroadcastCodePageWrite(paddr, /*origin_hart_id=*/-1);
    }
  };
  // Wire `on_irq_wake` unconditionally for both `--smp 1` and `--smp N` so
  // async host I/O events (UART RX, future VirtIO-net/console) wake parked WFI
  // harts immediately on a single unified path.
  board_cfg.on_irq_wake = [raw = machine.get()]() {
    if (raw->smp_ != nullptr) {
      raw->smp_->NotifyWakeAll();
    }
  };

  auto board_res = VirtBoard::Create(board_cfg);
  if (!board_res.IsOk()) {
    return board_res.GetStatus();
  }
  machine->board_ = std::move(board_res).Value();

  if (machine->user_net_ != nullptr) {
    machine->user_net_->SetRxCallback([raw = machine.get()](std::span<const uint8_t> frame) {
      VirtioMmioDevice* vnic_dev = raw->board_->VirtioNetDev();
      VirtioNetBackend* vnic = raw->board_->VirtioNet();
      if (vnic_dev == nullptr || vnic == nullptr) {
        return;
      }
      vnic_dev->WithLockedAccess(
          [&](VirtioTransportAccess& access) { vnic->PushRxFrame(frame, access); });
    });
  }

  // 3. Create the SMP coordinator and portable host async I/O event loop.
  machine->smp_ = std::make_unique<SmpCoordinator>(*machine->board_, machine->isa_, machine->harts_,
                                                   *machine->console_, machine->logger_);

  auto io_loop_res = IoEventLoop::Create();
  if (!io_loop_res.IsOk()) {
    return io_loop_res.GetStatus();
  }
  machine->io_loop_ = std::move(io_loop_res).Value();

  // 4. Construct shared SMP `CodeCache` (when `--smp > 1`), per-hart contexts,
  //    pluggable execution engines, and runtime hooks.
  const bool smp_mode = (cfg.num_harts > 1U);
  const VirtBootInfo& boot = machine->board_->BootInfo();

  if (smp_mode && cfg.exec_mode == MachineConfig::ExecMode::JIT) {
    const size_t shared_bytes =
        (cfg.shared_code_cache_bytes > 0U) ? cfg.shared_code_cache_bytes : kSmpCodeCacheBytes;
    auto shared_res = CreateSharedTbStore(shared_bytes, machine->board_->Bus(), machine->helpers_,
                                          cfg.enable_inline_stats);
    if (!shared_res.IsOk()) {
      return shared_res.GetStatus();
    }
    machine->shared_tb_store_ = std::move(shared_res).Value();
    machine->smp_->AttachSharedTbStore(machine->shared_tb_store_.get());
  }

  ExecutionOptions exec_opts{};
  exec_opts.dump_ir = cfg.dump_ir;
  exec_opts.dump_asm = cfg.dump_asm;
  exec_opts.trace_tb = machine->trace_tb_;
  exec_opts.trace_trap = machine->trace_trap_;
  exec_opts.enable_inline_stats = cfg.enable_inline_stats;
  exec_opts.code_cache_bytes = 0U;
  exec_opts.logger = machine->logger_;

  ExecutionCallbacks exec_cbs{};
  exec_cbs.should_stop = [raw = machine.get()]() { return raw->smp_->ShouldStop(); };
  exec_cbs.safepoint_requested = [raw = machine.get()]() {
    return raw->smp_->SafepointRequested();
  };
  exec_cbs.drain_pending_smc = [raw = machine.get()](HartContext& h) {
    raw->smp_->DrainPendingSmc(h);
  };
  exec_cbs.mark_code_page = [raw = machine.get()](HartContext& h, Addr paddr) {
    raw->smp_->MarkHartCodePage(h, paddr);
  };
  exec_cbs.clear_all_code_pages = [raw = machine.get()](HartContext& h) {
    raw->board_->Bus().ClearAllCodePages(h.hart_id);
  };
  exec_cbs.request_shared_flush = [raw = machine.get()](HartContext&) {
    raw->smp_->RequestSharedFlush();
  };

  machine->harts_.reserve(cfg.num_harts);
  for (uint32_t h = 0; h < cfg.num_harts; ++h) {
    auto code_page_cb = [raw = machine.get(), h](uint64_t paddr) {
      raw->smp_->BroadcastCodePageWrite(paddr, static_cast<int32_t>(h));
    };

    auto hart = std::make_unique<HartContext>(h, machine->isa_, machine->helpers_,
                                              machine->board_->Bus(), code_page_cb, smp_mode);

    if (cfg.exec_mode == MachineConfig::ExecMode::JIT) {
      auto eng_res =
          CreateJitExecutionEngine(*hart, machine->isa_, machine->board_->Bus(), machine->helpers_,
                                   exec_opts, exec_cbs, machine->shared_tb_store_.get());
      if (!eng_res.IsOk()) {
        return eng_res.GetStatus();
      }
      hart->engine = std::move(eng_res).Value();
    } else {
      hart->engine = CreateIrInterpExecutionEngine(exec_opts);
    }

    hart->csrs.SetMtimeSource([raw = machine.get()]() { return raw->board_->ClintDev().Mtime(); });

    hart->env.csrs = &hart->csrs;
    hart->env.mmu = &hart->mmu;
    hart->env.tlb = &hart->tlb;
    hart->env.bus = &machine->board_->Bus();
    hart->env.mmio_amo_mutex = &machine->mmio_amo_mutex_;
    hart->env.stats = &hart->stats;
    hart->env.stop_requested = machine->smp_->StopRequestedFlag();
    hart->env.on_flush_vaddr_cache = [raw = machine.get(), h]() {
      HartContext& target = *raw->harts_[h];
      target.engine->FlushVaddr(target);
    };
    hart->env.on_priv_change = [raw = machine.get(), h](PrivMode priv) {
      HartContext& target = *raw->harts_[h];
      target.engine->SyncPriv(target, priv);
    };
    hart->env.on_code_page_write = code_page_cb;
    hart->env.on_drain_smc = [raw = machine.get(), h]() {
      raw->smp_->DrainPendingSmc(*raw->harts_[h]);
    };

    // Standard RISC-V boot ABI: `a0 = hartid`, `a1 = dtb_paddr`, `a2 = fw_dynamic_info`.
    hart->cpu.pc = boot.entry_pc;
    hart->cpu.priv = PrivMode::MACHINE;
    hart->cpu.mhartid = h;
    hart->cpu.gpr[10] = h;
    hart->cpu.gpr[11] = boot.dtb_addr;
    hart->cpu.gpr[12] = boot.fw_dynamic_info_addr;
    hart->cpu.tlb_ptr = hart->tlb.Data();
    hart->cpu.machine_ptr = &hart->env;

    machine->harts_.push_back(std::move(hart));
  }

  // 5. Optionally bind the all-stop multi-hart GDB RSP server across all harts.
  if (!cfg.gdb_listen.empty()) {
    machine->gdb_adapter_ = std::make_unique<MachineGdbAdapter>(
        machine->harts_, machine->isa_,
        [raw = machine.get()]() {
          // Always invoked while all harts are parked at GDB's all-stop
          // safepoint (or before worker threads spawn), so flush
          // `shared_tb_store_` directly without re-entering `RunAtSafepoint`.
          if (raw->shared_tb_store_ != nullptr) {
            raw->shared_tb_store_->FlushAll();
          }
          for (auto& h : raw->harts_) {
            raw->smp_->FlushAllHartJit(*h);
          }
        },
        [raw = machine.get()]() {
          // Flush all 4 SoftTLB banks across every hart on watchpoint add/remove/clear
          // (strictly inside GDB's safepoint or entry pause).
          for (auto& h : raw->harts_) {
            h->mmu.FlushAllTlb();
          }
        });

    const auto* const watchpoints = &machine->gdb_adapter_->Watchpoints();
    for (auto& h : machine->harts_) {
      h->mmu.SetWatchpoints(watchpoints);
      h->env.gdb_watchpoints = watchpoints;
    }

    auto stub_res = GdbStub::Create(cfg.gdb_listen, *machine->gdb_adapter_, machine->logger_);
    if (!stub_res.IsOk()) {
      return stub_res.GetStatus();
    }
    machine->gdb_stub_ = std::move(stub_res).Value();
  }

  return machine;
}

uint16_t Machine::GdbBoundPort() const noexcept {
  return gdb_stub_ ? gdb_stub_->BoundPort() : 0U;
}

std::vector<uint16_t> Machine::BoundHostFwdPorts() const {
  return user_net_ ? user_net_->BoundHostFwdPorts() : std::vector<uint16_t>{};
}

Uart16550& Machine::Uart() noexcept {
  return board_->Uart();
}

const CpuState& Machine::Cpu(uint32_t hart_id) const noexcept {
  return harts_[hart_id]->cpu;
}

const CsrBank& Machine::Csrs(uint32_t hart_id) const noexcept {
  return harts_[hart_id]->csrs;
}

const AddressSpace& Machine::Bus() const noexcept {
  return board_->Bus();
}

AddressSpace& Machine::Bus() noexcept {
  return board_->Bus();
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

void Machine::AdvanceClintFromRetired(HartContext& hart, uint64_t max_expected_delta) {
  uint64_t delta = 0;
  if (hart.cpu.instret >= hart.last_instret &&
      (hart.cpu.instret - hart.last_instret) <= max_expected_delta) {
    delta = hart.cpu.instret - hart.last_instret;
  } else {
    // Guest wrote `minstret` explicitly during the previous slice; count the
    // instruction itself without letting CLINT jump or underflow.
    delta = 1ULL;
  }

  hart.last_instret = hart.cpu.instret;
  smp_->AddRetiredInsns(hart, delta);

  // Scale ticks by `num_harts` so aggregate `mtime` progression stays steady
  // across SMP core counts while still advancing whenever any single hart runs.
  const uint64_t effective_insns_per_tick = insns_per_tick_ * static_cast<uint64_t>(harts_.size());
  const uint64_t total = hart.tick_remainder + delta;
  const uint64_t ticks = total / effective_insns_per_tick;
  hart.tick_remainder = total % effective_insns_per_tick;
  if (ticks > 0ULL) {
    board_->ClintDev().AdvanceTicks(ticks);
  }
}

bool Machine::DeliverPendingIrq(HartContext& hart) {
  const auto irq = CheckPendingInterrupt(hart.cpu, hart.csrs);
  if (!irq.has_value()) {
    return false;
  }

  hart.env.wfi_requested = false;
  if (trace_irq_) {
    logger_->info("[irq] hart={} deliver code={} priv={} pc=0x{:x}", hart.hart_id, irq->code,
                  PrivModeName(hart.cpu.priv), hart.cpu.pc);
  }

  DeliverTrapToHart(hart, *irq, /*trace_trap=*/false, logger_.get());
  return true;
}

bool Machine::StepOneInstruction(HartContext& hart, int& exit_code) {
  const auto* bps = gdb_adapter_ ? &gdb_adapter_->AllBreakpoints() : nullptr;
  hart.engine->StepOne(hart, bps);
  return SyncAfterSlice(hart, 1ULL, exit_code);
}

bool Machine::SyncAfterSlice(HartContext& hart, uint64_t max_expected_delta, int& exit_code) {
  hart.stats.tlb_hits = hart.cpu.tlb_hits;
  hart.stats.indirect_cache_hits = hart.cpu.indirect_cache_hits;
  AdvanceClintFromRetired(hart, max_expected_delta);

  if (smp_->StopRequested()) {
    exit_code = smp_->FinalExitCode();
    return true;
  }

  const auto& tohost_addr = board_->BootInfo().tohost_addr;
  if (cfg_.enable_htif && tohost_addr.has_value()) {
    if (uint8_t* ptr = board_->Bus().DramHostPtr(*tohost_addr, sizeof(uint64_t))) {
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
        smp_->RequestStop(code);
        exit_code = smp_->FinalExitCode();
        return true;
      }
    }
  }

  if (cfg_.max_insns > 0ULL && smp_->TotalGuestInsns() >= cfg_.max_insns) {
    smp_->RequestStop(0);
    exit_code = smp_->FinalExitCode();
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

void Machine::SyncGdbWatch(bool arm) {
  if (io_loop_ == nullptr) {
    return;
  }

  if (!arm || gdb_stub_ == nullptr) {
    if (gdb_watch_id_ != kInvalidWatchId) {
      io_loop_->RemoveFd(gdb_watch_id_);
      gdb_watch_id_ = kInvalidWatchId;
      watched_gdb_fd_ = -1;
    }
    return;
  }

  const int fd = gdb_stub_->PollFd();
  if (fd < 0) {
    SyncGdbWatch(false);
    return;
  }

  if (fd != watched_gdb_fd_) {
    SyncGdbWatch(false);
    gdb_watch_id_ = io_loop_->AddFd(
        fd, PollEvents::kRead,
        [this](int /*fd*/, PollEvents /*revents*/) {
          gdb_wake_requested_.store(true, std::memory_order_release);
          smp_->NotifyWakeAll();
        },
        /*oneshot=*/true);
    watched_gdb_fd_ = fd;
    return;
  }

  if (gdb_watch_id_ != kInvalidWatchId) {
    (void)io_loop_->UpdateFd(gdb_watch_id_, PollEvents::kRead);
  }
}

Status Machine::PerformWarmReboot() {
  // All hart worker threads and `IoEventLoop` are guaranteed stopped here, so
  // we can reset peripherals, tear down active guest NAT flows, reload DRAM +
  // boot images, and reinitialize every hart cleanly without data races.
  board_->ResetDevices();
  if (user_net_ != nullptr) {
    user_net_->Reset();
  }

  if (const Status reload_st = board_->ReloadBootImages(); !reload_st.IsOk()) {
    return reload_st;
  }

  // All worker threads are joined here, so resetting the shared `CodeCache`
  // directly is race-free before reinitializing each hart's local cache.
  if (shared_tb_store_ != nullptr) {
    shared_tb_store_->FlushAll();
  }

  const VirtBootInfo& boot = board_->BootInfo();
  for (auto& hart : harts_) {
    smp_->FlushAllHartJit(*hart);

    {
      std::lock_guard<std::mutex> lock(hart->smc_mu);
      hart->pending_smc_pages.clear();
      hart->has_pending_smc.store(false, std::memory_order_release);
    }

    hart->tlb.FlushAll();
    hart->tlb.SetActiveBank(TlbBank::MACHINE);
    hart->csrs.Reset();

    // Preserve accumulated inline JIT counters (`tlb_hits`, `indirect_cache_hits`)
    // and the engine-owned `jump_cache_ptr` while restoring architectural CPU
    // state to the standard RISC-V power-on / boot ABI.
    const uint64_t saved_tlb_hits = hart->cpu.tlb_hits;
    const uint64_t saved_indirect_hits = hart->cpu.indirect_cache_hits;
    void* const saved_jump_cache = hart->cpu.jump_cache_ptr;

    hart->cpu = CpuState{};
    hart->cpu.pc = boot.entry_pc;
    hart->cpu.priv = PrivMode::MACHINE;
    hart->cpu.mhartid = hart->hart_id;
    hart->cpu.gpr[10] = hart->hart_id;
    hart->cpu.gpr[11] = boot.dtb_addr;
    hart->cpu.gpr[12] = boot.fw_dynamic_info_addr;
    hart->cpu.tlb_ptr = hart->tlb.Data();
    hart->cpu.jump_cache_ptr = saved_jump_cache;
    hart->cpu.machine_ptr = &hart->env;
    hart->cpu.tlb_hits = saved_tlb_hits;
    hart->cpu.indirect_cache_hits = saved_indirect_hits;

    hart->env.wfi_requested = false;
    hart->env.suppress_gdb_watchpoints_once = false;
    hart->env.gdb_watch_hit = false;
    hart->env.gdb_watch_info = {};
    hart->last_instret = 0ULL;
    hart->tick_remainder = 0ULL;

    if (hart->engine != nullptr) {
      hart->engine->SyncPriv(*hart, PrivMode::MACHINE);
    }
  }

  gdb_wake_requested_.store(false, std::memory_order_release);
  gdb_wfi_interrupted_.store(false, std::memory_order_release);
  gdb_exit_notified_.store(false, std::memory_order_release);
  smp_->PrepareForReboot();
  return Status::Ok();
}

bool Machine::ShouldNotifyGdbExit() const noexcept {
  // Keep the GDB TCP session and breakpoints alive across warm reboots; only
  // report process exit (`W<exit_code>`) when the machine is terminating.
  const bool reached_insn_limit =
      (cfg_.max_insns > 0ULL && smp_->TotalGuestInsns() >= cfg_.max_insns);
  return !(smp_->RebootRequested() && !cfg_.no_reboot && !console_->SigintReceived() &&
           !reached_insn_limit);
}

void Machine::ServeGdbSession(uint32_t initial_stop_hart, GdbStopReason initial_reason,
                              Addr initial_watch_addr) {
  if (gdb_stub_ == nullptr || gdb_adapter_ == nullptr) {
    return;
  }

  // Record that an interactive GDB stop ran in this safepoint so any sibling
  // follower waiting on a concurrent `Ctrl-C` or stale watchpoint hit does not
  // trigger a duplicate or phantom stop.
  gdb_stop_epoch_.fetch_add(1U, std::memory_order_acq_rel);

  // Synchronously detach the GDB fd from `IoEventLoop` before entering
  // `ServeUntilResume` so `IoEventLoop` never polls a socket owned by `GdbStub`.
  SyncGdbWatch(false);
  gdb_wake_requested_.store(false, std::memory_order_release);
  gdb_wfi_interrupted_.store(false, std::memory_order_release);

  auto is_watch_reason = [](GdbStopReason r) noexcept {
    return r == GdbStopReason::WATCH_WRITE || r == GdbStopReason::WATCH_READ ||
           r == GdbStopReason::WATCH_ACCESS;
  };
  auto watch_reason_for = [](WatchpointType t) noexcept {
    switch (t) {
      case WatchpointType::WRITE:
        return GdbStopReason::WATCH_WRITE;
      case WatchpointType::READ:
        return GdbStopReason::WATCH_READ;
      case WatchpointType::ACCESS:
        return GdbStopReason::WATCH_ACCESS;
    }
    return GdbStopReason::WATCH_WRITE;
  };

  const auto* const active_bps = &gdb_adapter_->AllBreakpoints();
  uint32_t cur_hart = (initial_stop_hart < harts_.size()) ? initial_stop_hart : 0U;
  GdbStopReason reason = initial_reason;
  Addr watch_addr = initial_watch_addr;
  int exit_code = 0;

  // Track harts that reported stopping on a breakpoint or pre-access watchpoint
  // during this session. Keying watchpoint stops on the exact stopped `pc`
  // ensures editing `$pc` via `P20=...` / `set $pc = ...` never leaks
  // watchpoint or IRQ suppression onto the newly selected instruction.
  std::array<bool, kMaxHarts> reported_bp_harts{};
  std::array<std::optional<Addr>, kMaxHarts> reported_watch_pc{};
  if (initial_reason == GdbStopReason::SW_BREAK || initial_reason == GdbStopReason::HW_BREAK) {
    reported_bp_harts[cur_hart] = true;
  }
  if (is_watch_reason(initial_reason)) {
    reported_watch_pc[cur_hart] = harts_[cur_hart]->cpu.pc;
  }

  auto is_at_reported_watch = [&](uint32_t hid) noexcept {
    return hid < harts_.size() && reported_watch_pc[hid].has_value() &&
           *reported_watch_pc[hid] == harts_[hid]->cpu.pc;
  };

  auto notify_exit_once = [this](int code) {
    if (ShouldNotifyGdbExit() && !gdb_exit_notified_.exchange(true, std::memory_order_acq_rel)) {
      gdb_stub_->NotifyExit(code);
    }
  };

  // Steps `hid` over a reported pre-access watchpoint (suppressing GDB
  // watchpoints for that single instruction so raw RSP clients issuing `c`
  // without removing `Z2`/`Z3`/`Z4` advance cleanly) OR over an active
  // breakpoint (without suppressing watchpoints so a co-located BP + watchpoint
  // on the same load/store reports the watchpoint immediately instead of
  // infinitely re-hitting the breakpoint).
  auto step_over_if_bp_or_watch = [&](uint32_t hid, bool& hit_new_watch,
                                      WatchpointHit& new_watch) -> bool {
    hit_new_watch = false;
    if (hid >= harts_.size()) {
      return false;
    }

    HartContext& target = *harts_[hid];
    if (is_at_reported_watch(hid)) {
      reported_watch_pc[hid].reset();
      reported_bp_harts[hid] = false;
      target.env.wfi_requested = false;
      target.env.gdb_watch_hit = false;
      target.env.suppress_gdb_watchpoints_once = true;
      const bool exited = StepOneInstruction(target, exit_code);
      target.env.suppress_gdb_watchpoints_once = false;
      if (exited) {
        notify_exit_once(exit_code);
        return true;
      }
      return false;
    }

    if (!active_bps->contains(target.cpu.pc)) {
      return false;
    }

    reported_bp_harts[hid] = false;
    target.env.wfi_requested = false;
    target.env.gdb_watch_hit = false;
    const bool exited = StepOneInstruction(target, exit_code);
    if (target.env.gdb_watch_hit) {
      new_watch = target.env.gdb_watch_info;
      target.env.gdb_watch_hit = false;
      hit_new_watch = true;
      return false;
    }
    if (exited) {
      notify_exit_once(exit_code);
      return true;
    }
    return false;
  };

  for (;;) {
    const GdbResumeRequest resume = gdb_stub_->ServeUntilResume(
        reason, cur_hart, exit_code, [this]() { return console_->SigintReceived(); }, watch_addr);

    if (resume.action == GdbAction::KILL) {
      smp_->RequestStop(0);
      return;
    }

    if (resume.action == GdbAction::DETACH) {
      SyncGdbWatch(true);
      return;
    }

    if (resume.action == GdbAction::STEP) {
      const uint32_t target_id =
          (resume.target_hart < harts_.size()) ? resume.target_hart : cur_hart;
      HartContext& target = *harts_[target_id];
      const bool stepping_reported_watch = is_at_reported_watch(target_id);
      reported_bp_harts[target_id] = false;
      reported_watch_pc[target_id].reset();

      // Suppress pending IRQ delivery specifically when stepping over a
      // reported pre-access watchpoint so GNU GDB's non-steppable `rwatch`/
      // `awatch` (`z3`/`z4` + `vCont;s`) always retires the watched instruction
      // instead of being diverted into a timer/IPI trap handler.
      if (!stepping_reported_watch) {
        board_->SyncHartIrqLines(target.hart_id, target.csrs);
        if (DeliverPendingIrq(target)) {
          cur_hart = target_id;
          reason = GdbStopReason::TRAP;
          watch_addr = 0ULL;
          continue;
        }
      }

      target.env.wfi_requested = false;
      target.env.gdb_watch_hit = false;
      target.env.suppress_gdb_watchpoints_once = stepping_reported_watch;
      const bool exited = StepOneInstruction(target, exit_code);
      target.env.suppress_gdb_watchpoints_once = false;

      if (target.env.gdb_watch_hit) {
        const WatchpointHit hit = target.env.gdb_watch_info;
        target.env.gdb_watch_hit = false;
        cur_hart = target_id;
        reason = watch_reason_for(hit.type);
        watch_addr = hit.addr;
        reported_watch_pc[target_id] = target.cpu.pc;
        continue;
      }

      if (exited) {
        notify_exit_once(exit_code);
        return;
      }

      cur_hart = target_id;
      reason = GdbStopReason::TRAP;
      watch_addr = 0ULL;
      continue;
    }

    if (resume.action == GdbAction::CONTINUE) {
      bool hit_new_watch = false;
      WatchpointHit new_watch{};
      if (step_over_if_bp_or_watch(cur_hart, hit_new_watch, new_watch)) {
        return;
      }
      if (hit_new_watch) {
        reason = watch_reason_for(new_watch.type);
        watch_addr = new_watch.addr;
        reported_watch_pc[cur_hart] = harts_[cur_hart]->cpu.pc;
        continue;
      }

      // Step over any sibling hart still parked on a previously reported
      // breakpoint or pre-access watchpoint (not just `initial_stop_hart`,
      // since cross-hart stepping can update `cur_hart` after a sibling hit).
      // Any remaining unstepped harts retain their `reported_*` entries if a
      // sibling hits a new co-located watchpoint and re-enters `ServeUntilResume`.
      for (uint32_t hid = 0U; hid < harts_.size(); ++hid) {
        if (hid == cur_hart || (!reported_bp_harts[hid] && !is_at_reported_watch(hid))) {
          continue;
        }
        if (step_over_if_bp_or_watch(hid, hit_new_watch, new_watch)) {
          return;
        }
        if (hit_new_watch) {
          cur_hart = hid;
          reason = watch_reason_for(new_watch.type);
          watch_addr = new_watch.addr;
          reported_watch_pc[hid] = harts_[hid]->cpu.pc;
          break;
        }
      }
      if (hit_new_watch) {
        continue;
      }

      // If pipelined bytes (for example `$c#63\x03`) are already buffered in
      // `GdbStub`'s parser, signal an immediate wake on Hart 0 rather than
      // waiting for kernel socket readiness.
      if (gdb_stub_->HasPendingEvents()) {
        gdb_wake_requested_.store(true, std::memory_order_release);
      } else {
        SyncGdbWatch(true);
      }
      return;
    }
  }
}

void Machine::EnterGdbStop(uint32_t hart_id, GdbStopReason reason, Addr watch_addr,
                           uint64_t expected_stop_epoch) {
  if (gdb_stub_ == nullptr || gdb_adapter_ == nullptr) {
    return;
  }

  if (reason == GdbStopReason::INTERRUPT) {
    // Distinguish a concurrent `SharedTbStore` `CodeCache` flush from a real
    // GDB stop via `gdb_stop_epoch_`: if a flush won the safepoint first, retry
    // so `Ctrl-C` / late-attach is never lost and `gdb_watch_id_` is re-armed.
    const uint64_t start_epoch = gdb_stop_epoch_.load(std::memory_order_acquire);
    while (!smp_->StopRequested()) {
      const bool ran = smp_->RunAtSafepoint([&]() { ServeGdbSession(hart_id, reason); },
                                            /*wake_wfi_after=*/true);
      if (ran) {
        return;
      }
      if (gdb_stop_epoch_.load(std::memory_order_acquire) != start_epoch) {
        return;
      }
    }
    return;
  }

  if (reason == GdbStopReason::WATCH_WRITE || reason == GdbStopReason::WATCH_READ ||
      reason == GdbStopReason::WATCH_ACCESS) {
    // Watchpoint hit on `hart_id`: re-verify inside the safepoint that the
    // client is still connected, no earlier GDB stop ran since `RunSlice`
    // (which could have deleted this watchpoint or modified `hart_id`'s `$pc`),
    // and at least one watchpoint remains active. If a `CodeCache` flush won
    // first (`RunAtSafepoint` returned `false`), `hart_id`'s pre-access `pc`
    // naturally re-executes and re-triggers cleanly on the next loop iteration.
    (void)smp_->RunAtSafepoint(
        [&]() {
          if (!gdb_stub_->HasClient()) {
            gdb_adapter_->ClearAllBreakpoints();
            SyncGdbWatch(true);
            return;
          }
          if (gdb_stop_epoch_.load(std::memory_order_acquire) != expected_stop_epoch ||
              gdb_adapter_->Watchpoints().empty()) {
            return;
          }
          ServeGdbSession(hart_id, reason, watch_addr);
        },
        /*wake_wfi_after=*/true);
    return;
  }

  // Breakpoint hit on `hart_id`: re-check inside the safepoint in case another
  // hart stopped first and the user removed this breakpoint before continuing,
  // or the client disconnected abruptly while this hart was racing into the
  // safepoint. If a `CodeCache` flush won first (`RunAtSafepoint` returned
  // `false`), the caller naturally re-checks `active_bps->contains(hart.cpu.pc)`
  // on its next loop iteration.
  (void)smp_->RunAtSafepoint(
      [&]() {
        if (!gdb_stub_->HasClient()) {
          gdb_adapter_->ClearAllBreakpoints();
          SyncGdbWatch(true);
          return;
        }
        const Addr pc = harts_[hart_id]->cpu.pc;
        if (gdb_adapter_->AllBreakpoints().contains(pc)) {
          ServeGdbSession(hart_id, gdb_adapter_->BreakpointStopReason(pc));
        }
      },
      /*wake_wfi_after=*/true);
}

void Machine::ClearGdbBreakpointsAtSafepoint() {
  if (gdb_adapter_ == nullptr || gdb_stub_ == nullptr) {
    return;
  }

  // Abrupt client disconnect while harts are running: clear breakpoints, flush
  // `SharedTbStore` + all hart caches, and re-arm `listen_fd_` strictly inside
  // a global safepoint so no sibling hart races on `all_breakpoints_` or JIT code.
  while (!smp_->StopRequested()) {
    const bool ran = smp_->RunAtSafepoint(
        [&]() {
          if (!gdb_stub_->HasClient()) {
            gdb_adapter_->ClearAllBreakpoints();
            SyncGdbWatch(true);
          }
        },
        /*wake_wfi_after=*/false);
    if (ran) {
      return;
    }
  }
}

Status Machine::RunHartLoop(HartContext& hart, bool is_primary) {
  // Always deregister this hart from the global safepoint barrier on ANY exit
  // path (normal shutdown, WFI halt, or error) so a sibling hart leading a
  // shared `CodeCache` flush or GDB stop can never stall waiting for an exited worker.
  struct HartExitGuard {
    SmpCoordinator& smp;
    explicit HartExitGuard(SmpCoordinator& s) : smp(s) {}
    ~HartExitGuard() { smp.MarkHartExited(); }
  };
  HartExitGuard exit_guard(*smp_);

  int exit_code = 0;
  const uint64_t base_slice_budget =
      (cfg_.enable_htif && board_->BootInfo().tohost_addr.has_value()) ? kHtifSliceBudget
                                                                       : kDefaultSliceBudget;

  // `all_breakpoints_` is mutated strictly while all harts are parked at GDB's
  // all-stop safepoint, so every hart can probe it lock-free while running.
  const auto* const active_bps =
      (gdb_adapter_ != nullptr) ? &gdb_adapter_->AllBreakpoints() : nullptr;

  auto has_external_wake_sources = [this]() -> bool {
    // Keep GDB and in-flight async VirtIO disk/fs I/O counted as live external
    // wake sources so headless guests parked in `WFI` while waiting for an
    // async completion IRQ never halt prematurely.
    return (io_loop_ != nullptr && io_loop_->HasActiveFdWatches()) ||
           (gdb_stub_ != nullptr && gdb_stub_->PollFd() >= 0) || board_->HasInFlightAsyncIo();
  };
  auto extra_wake_ready = [this, is_primary]() -> bool {
    return is_primary && gdb_stub_ != nullptr &&
           gdb_wake_requested_.load(std::memory_order_acquire);
  };

  for (;;) {
    if (console_->SigintReceived()) {
      smp_->RequestStop(0);
      break;
    }

    if (smp_->StopRequested()) {
      break;
    }

    smp_->CheckSafepoint();
    smp_->DrainPendingSmc(hart);

    // Primary-hart GDB socket event servicing (`Ctrl-C`, late attach, disconnect).
    if (is_primary && gdb_stub_ != nullptr) {
      const bool wfi_wake = gdb_wfi_interrupted_.exchange(false, std::memory_order_acq_rel);
      const bool fd_wake = gdb_wake_requested_.exchange(false, std::memory_order_acq_rel);
      if (wfi_wake || fd_wake) {
        // Detach the fd from `IoEventLoop` BEFORE polling so an abrupt EOF
        // closing `client_fd_` never violates `IoEventLoop`'s fd lifetime rule.
        SyncGdbWatch(false);
        bool disconnected = false;
        if (gdb_stub_->PollRunningDeferredDisconnect(disconnected)) {
          EnterGdbStop(hart.hart_id, GdbStopReason::INTERRUPT);
          continue;
        }
        if (disconnected) {
          ClearGdbBreakpointsAtSafepoint();
          continue;
        }
        SyncGdbWatch(true);
      }
    }

    board_->SyncHartIrqLines(hart.hart_id, hart.csrs);
    (void)DeliverPendingIrq(hart);

    if (gdb_stub_ != nullptr && active_bps != nullptr && active_bps->contains(hart.cpu.pc)) {
      EnterGdbStop(hart.hart_id, gdb_adapter_->BreakpointStopReason(hart.cpu.pc));
      continue;
    }

    if (hart.env.wfi_requested) {
      const WfiOutcome wfi = smp_->HandleWfiIdle(hart, has_external_wake_sources, extra_wake_ready);
      if (wfi.external_wake) {
        gdb_wfi_interrupted_.store(true, std::memory_order_release);
      }
      if (!wfi.keep_running) {
        if (harts_.size() == 1U) {
          smp_->RequestStop(0);
        }
        break;
      }
      continue;
    }

    uint64_t slice_budget = base_slice_budget;
    if (cfg_.max_insns > 0ULL) {
      const uint64_t retired = smp_->TotalGuestInsns();
      if (retired >= cfg_.max_insns) {
        smp_->RequestStop(0);
        break;
      }
      slice_budget = std::min(slice_budget, cfg_.max_insns - retired);
    }

    const uint64_t slice_stop_epoch = gdb_stop_epoch_.load(std::memory_order_acquire);
    hart.env.gdb_watch_hit = false;

    auto slice_res = hart.engine->RunSlice(hart, slice_budget, active_bps);
    if (!slice_res.IsOk()) {
      smp_->RequestStop(1);
      return slice_res.GetStatus();
    }

    // Park immediately if a sibling hart requested a shared `CodeCache` flush
    // or GDB all-stop pause while this hart was exiting `RunSlice`.
    smp_->CheckSafepoint();

    if (SyncAfterSlice(hart, slice_res.Value().max_expected_insns, exit_code)) {
      break;
    }

    if (gdb_stub_ != nullptr && slice_res.Value().hit_watchpoint && hart.env.gdb_watch_hit) {
      const WatchpointHit hit = hart.env.gdb_watch_info;
      hart.env.gdb_watch_hit = false;
      // If a sibling hart ran a GDB session while we were parked at
      // `CheckSafepoint()`, drop this potentially stale hit and let `pc`
      // re-execute cleanly on the next loop iteration.
      if (gdb_stop_epoch_.load(std::memory_order_acquire) == slice_stop_epoch) {
        const GdbStopReason wp_reason =
            (hit.type == WatchpointType::WRITE)  ? GdbStopReason::WATCH_WRITE
            : (hit.type == WatchpointType::READ) ? GdbStopReason::WATCH_READ
                                                 : GdbStopReason::WATCH_ACCESS;
        EnterGdbStop(hart.hart_id, wp_reason, hit.addr, slice_stop_epoch);
      }
      continue;
    }

    if (gdb_stub_ != nullptr && slice_res.Value().hit_breakpoint) {
      EnterGdbStop(hart.hart_id, gdb_adapter_->BreakpointStopReason(hart.cpu.pc));
    }
  }

  return Status::Ok();
}

Result<int> Machine::Run() {
  smp_->ResetRunState();
  gdb_wake_requested_.store(false, std::memory_order_release);
  gdb_wfi_interrupted_.store(false, std::memory_order_release);
  gdb_stop_epoch_.store(0ULL, std::memory_order_release);
  gdb_exit_notified_.store(false, std::memory_order_release);

  // Activate raw TTY mode (if interactive) and `SIGINT`/`SIGWINCH` capture for
  // this run, seed initial VirtIO-console dimensions, wire RTC alarms, attach
  // stdin/resize watches to `IoEventLoop`, and start the host I/O thread.
  auto console_session = console_->BeginSession();

  auto sync_console_size = [this](uint16_t cols, uint16_t rows, bool notify_guest) {
    VirtioMmioDevice* vcon_dev = board_->VirtioConsoleDev();
    VirtioConsoleBackend* vcon = board_->VirtioConsole();
    if (vcon_dev == nullptr || vcon == nullptr) {
      return;
    }
    vcon_dev->WithLockedAccess([&](VirtioTransportAccess& access) {
      vcon->SetSize(cols, rows, notify_guest ? &access : nullptr);
    });
  };

  auto attach_io_and_start = [&]() -> Status {
    uint16_t init_cols = 0U;
    uint16_t init_rows = 0U;
    if (console_->QueryTerminalSize(init_cols, init_rows)) {
      sync_console_size(init_cols, init_rows, /*notify_guest=*/false);
    }

    board_->Rtc().SetAlarmScheduler(
        [this](uint64_t delay_ms, std::function<void()> on_fire) -> uint64_t {
          return static_cast<uint64_t>(io_loop_->AddTimer(std::chrono::milliseconds(delay_ms),
                                                          /*repeating=*/false, std::move(on_fire)));
        },
        [this](uint64_t timer_id) { io_loop_->RemoveTimer(static_cast<TimerId>(timer_id)); });

    auto route_rx_byte = [this](uint8_t b) {
      VirtioMmioDevice* vcon_dev = board_->VirtioConsoleDev();
      VirtioConsoleBackend* vcon = board_->VirtioConsole();
      const bool use_virtio = (vcon_dev != nullptr && vcon != nullptr) &&
                              (cfg_.console_mode == MachineConfig::ConsoleMode::VIRTIO ||
                               (cfg_.console_mode == MachineConfig::ConsoleMode::AUTO &&
                                vcon_dev->IsDriverOkAndQueueReady(VirtioConsoleBackend::kQueueRx)));
      if (use_virtio) {
        vcon_dev->WithLockedAccess(
            [&](VirtioTransportAccess& access) { vcon->PushRxByte(b, access); });
      } else {
        board_->Uart().PushRxByte(b);
      }
    };

    console_->AttachToEventLoop(
        *io_loop_, std::move(route_rx_byte), [this]() { smp_->RequestStop(0); },
        [this]() { smp_->NotifyWakeAll(); },
        [&](uint16_t cols, uint16_t rows) {
          sync_console_size(cols, rows, /*notify_guest=*/true);
        });

    if (user_net_ != nullptr) {
      user_net_->AttachToEventLoop(*io_loop_);
    }

    const Status io_st = io_loop_->Start();
    if (!io_st.IsOk()) {
      if (user_net_ != nullptr) {
        user_net_->DetachFromEventLoop();
      }
      board_->Rtc().SetAlarmScheduler({}, {});
      console_->DetachFromEventLoop();
    }
    return io_st;
  };

  auto detach_io_and_stop = [&]() {
    // Tear down all host I/O watches, networking watches, RTC timers, join
    // the I/O thread, and drain any in-flight async VirtIO requests strictly
    // BEFORE `PerformWarmReboot()`, `console_session` teardown, or returning.
    SyncGdbWatch(false);
    if (user_net_ != nullptr) {
      user_net_->DetachFromEventLoop();
    }
    board_->Rtc().SetAlarmScheduler({}, {});
    console_->DetachFromEventLoop();
    io_loop_->Stop();
    board_->DrainAsyncIo();
  };

  if (const Status io_st = attach_io_and_start(); !io_st.IsOk()) {
    return io_st;
  }

  const auto t_start = std::chrono::steady_clock::now();

  Status primary_st = Status::Ok();
  for (size_t boot_idx = 0;; ++boot_idx) {
    const bool initial_gdb_wait = (boot_idx == 0U && cfg_.gdb_wait);
    gdb_exit_notified_.store(false, std::memory_order_release);

    // Serve initial `--gdb` entry pause strictly BEFORE spawning secondary hart
    // threads so all harts start deterministically frozen at the entry PC.
    if (gdb_stub_ != nullptr) {
      if (initial_gdb_wait) {
        ServeGdbSession(/*initial_stop_hart=*/0U, GdbStopReason::TRAP);
      } else {
        SyncGdbWatch(true);
      }
    }

    if (!smp_->StopRequested()) {
      if (harts_.size() == 1U) {
        primary_st = RunHartLoop(*harts_[0], /*is_primary=*/true);
      } else {
        std::vector<std::thread> workers;
        workers.reserve(harts_.size() - 1U);
        for (size_t h = 1; h < harts_.size(); ++h) {
          workers.emplace_back([this, h]() {
            const Status st = RunHartLoop(*harts_[h], /*is_primary=*/false);
            if (!st.IsOk()) {
              smp_->RecordWorkerError(st);
            }
          });
        }

        primary_st = RunHartLoop(*harts_[0], /*is_primary=*/true);

        // Ensure all worker threads observe termination and wake from WFI cleanly.
        smp_->RequestStop(smp_->FinalExitCode());
        for (std::thread& worker : workers) {
          if (worker.joinable()) {
            worker.join();
          }
        }
      }
    }

    detach_io_and_stop();

    const bool reached_insn_limit =
        (cfg_.max_insns > 0ULL && smp_->TotalGuestInsns() >= cfg_.max_insns);
    const bool should_reboot = primary_st.IsOk() && !smp_->HasWorkerError() &&
                               !console_->SigintReceived() && !reached_insn_limit &&
                               smp_->RebootRequested() && !cfg_.no_reboot;
    if (!should_reboot) {
      if (gdb_stub_ != nullptr && !gdb_exit_notified_.exchange(true, std::memory_order_acq_rel)) {
        gdb_stub_->NotifyExit(smp_->FinalExitCode());
      }
      break;
    }

    primary_st = PerformWarmReboot();
    if (!primary_st.IsOk()) {
      break;
    }

    if (const Status io_st = attach_io_and_start(); !io_st.IsOk()) {
      primary_st = io_st;
      break;
    }
  }

  const auto t_end = std::chrono::steady_clock::now();
  wall_seconds_ = std::chrono::duration<double>(t_end - t_start).count();

  // Aggregate execution statistics across all harts (plus shared SMP store counters).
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
  if (shared_tb_store_ != nullptr) {
    stats_.direct_chain_hits += shared_tb_store_->ChainCount();
    stats_.code_cache_flushes += shared_tb_store_->FlushCount();
    stats_.page_invalidations += shared_tb_store_->PageInvalidationCount();
  }

  if (cfg_.print_stats) {
    PrintStatsSummary();
  }

  if (!primary_st.IsOk()) {
    return primary_st;
  }
  if (smp_->HasWorkerError()) {
    return smp_->WorkerError();
  }

  return smp_->FinalExitCode();
}

}  // namespace prism
