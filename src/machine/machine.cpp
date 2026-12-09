// =============================================================================
// machine/machine.cpp — Full-System Multi-Hart RISC-V Machine Orchestrator
// =============================================================================

#include "machine/machine.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <utility>

#include <fmt/format.h>
#include <spdlog/logger.h>
#include <spdlog/sinks/stdout_color_sinks.h>

#include "core/csr.hpp"
#include "core/trap.hpp"
#include "debug/gdb_target.hpp"
#include "devices/virtio_console.hpp"
#include "devices/virtio_mmio.hpp"
#include "devices/virtio_net.hpp"
#include "io/io_event_loop.hpp"
#include "jit/shared_tb_store.hpp"
#include "machine/execution_engine.hpp"
#include "machine/gdb_session_controller.hpp"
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
      console_(std::make_unique<HostConsole>(cfg.runtime.enable_stdin)),
      insns_per_tick_(std::max<uint64_t>(1ULL, cfg.runtime.insns_per_tick)) {}

Machine::~Machine() {
  // 1. Shut down `VirtBoard`'s async VirtIO worker pool strictly BEFORE `smp_`,
  //    `harts_`, and `shared_tb_store_` are destroyed so background workers
  //    cannot invoke `on_dma_code_page_write` or `on_irq_wake` on destroyed
  //    members, and clear RTC alarm hooks so no live timer can fire into
  //    `board_` during teardown.
  if (board_ != nullptr) {
    board_->ShutdownAsyncIo();
    board_->Rtc().SetAlarmScheduler({}, {});
  }

  // 2. Detach all active watchers (`gdb_`, `console_`, `user_net_`) from
  //    `io_loop_` before stopping the host I/O thread so abnormal exits or
  //    never-run machines still unwind cleanly.
  if (gdb_ != nullptr) {
    gdb_->SyncWatch(false);
  }
  if (console_ != nullptr) {
    console_->DetachFromEventLoop();
  }
  if (user_net_ != nullptr) {
    user_net_->DetachFromEventLoop();
  }

  // 3. Join the host I/O loop thread before reverse member destruction tears
  //    down `gdb_` -> `smp_` -> `harts_` -> `shared_tb_store_` -> `board_` ->
  //    `user_net_` -> `console_` -> `io_loop_`.
  if (io_loop_ != nullptr) {
    io_loop_->Stop();
  }
}

Result<std::unique_ptr<Machine>> Machine::Create(const MachineConfig& cfg) {
  // 1. Validate CLI / embedding configuration before allocating any hardware.
  if (cfg.boot.kernel_path.empty()) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "MachineConfig::boot.kernel_path must not be empty");
  }

  if (cfg.platform.num_harts == 0U || cfg.platform.num_harts > kMaxHarts) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                          "MachineConfig::platform.num_harts must be in range 1..{} (got {})",
                          kMaxHarts, cfg.platform.num_harts);
  }

  if (cfg.boot.bios_path.empty() && !cfg.boot.initrd_path.empty()) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "Machine: --initrd requires --bios (OpenSBI firmware)");
  }

  if (cfg.boot.bios_path.empty() && !cfg.boot.dtb_dump_path.empty()) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "Machine: --dtb-dump requires --bios (OpenSBI firmware)");
  }

  auto isa_res = IsaConfig::Parse(cfg.platform.isa_str);
  if (!isa_res.IsOk()) {
    return isa_res.GetStatus();
  }

  // Reject reserved but unimplemented extensions (e.g. `V`) before booting so
  // the guest never receives false hardware capabilities in `misa` or the DTB.
  if (isa_res.Value().UnimplementedMask() != 0ULL) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                          "Machine: unimplemented RV64 ISA extension(s) requested: {}",
                          isa_res.Value().FormatUnimplemented());
  }

  std::unique_ptr<Machine> machine(new Machine(cfg, isa_res.Value()));
  machine->logger_->set_pattern("%v");
  if (const Status trace_st = machine->ConfigureTracing(); !trace_st.IsOk()) {
    return trace_st;
  }

  // 2. Optionally initialize user-mode networking (`libslirp` NAT + eager `hostfwd` bind).
  if (cfg.platform.net_mode == MachineConfig::NetMode::USER) {
    UserNetConfig net_cfg{};
    net_cfg.hostfwd_rules = cfg.platform.hostfwd_rules;
    auto net_res = UserNetBackend::Create(net_cfg);
    if (!net_res.IsOk()) {
      return net_res.GetStatus();
    }
    machine->user_net_ = std::move(net_res).Value();
  }

  // 3. Assemble the QEMU `virt` board (DRAM, MMIO devices, disk, NIC, and boot images).
  VirtBoardConfig board_cfg{};
  board_cfg.ram_mb = cfg.platform.ram_mb;
  board_cfg.num_harts = cfg.platform.num_harts;
  board_cfg.isa = machine->isa_;
  board_cfg.bios_path = cfg.boot.bios_path;
  board_cfg.kernel_path = cfg.boot.kernel_path;
  board_cfg.initrd_path = cfg.boot.initrd_path;
  board_cfg.cmdline = cfg.boot.cmdline;
  board_cfg.dtb_dump_path = cfg.boot.dtb_dump_path;
  board_cfg.disk_path = cfg.boot.disk_path;
  board_cfg.enable_virtio_rng = cfg.platform.enable_virtio_rng;
  board_cfg.enable_virtio_console = (cfg.platform.console_mode != MachineConfig::ConsoleMode::UART);
  board_cfg.net_backend = machine->user_net_.get();
  board_cfg.shares = cfg.platform.shares;
  board_cfg.uart_tx_callback = cfg.runtime.uart_tx_callback;
  board_cfg.on_poweroff = [raw = machine.get()](int exit_code) {
    if (raw->smp_ != nullptr) {
      raw->smp_->RequestStop(exit_code);
    }
  };
  board_cfg.on_reset = [raw = machine.get()]() {
    if (raw->smp_ != nullptr) {
      if (raw->cfg_.platform.no_reboot) {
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
  // async host I/O events (UART RX, VirtIO-net/console/blk/fs, RTC alarms) wake
  // parked WFI harts immediately on a single unified path.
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
  const bool smp_mode = (cfg.platform.num_harts > 1U);
  const VirtBootInfo& boot = machine->board_->BootInfo();
  const HartBootParams hart_boot{
      .entry_pc = boot.entry_pc,
      .dtb_addr = boot.dtb_addr,
      .fw_dynamic_info_addr = boot.fw_dynamic_info_addr,
  };

  if (smp_mode && cfg.platform.exec_mode == MachineConfig::ExecMode::JIT) {
    const size_t shared_bytes = (cfg.runtime.shared_code_cache_bytes > 0U)
                                    ? cfg.runtime.shared_code_cache_bytes
                                    : kSmpCodeCacheBytes;
    auto shared_res = CreateSharedTbStore(shared_bytes, machine->board_->Bus(), machine->helpers_,
                                          cfg.debug.enable_inline_stats);
    if (!shared_res.IsOk()) {
      return shared_res.GetStatus();
    }
    machine->shared_tb_store_ = std::move(shared_res).Value();
    machine->smp_->AttachSharedTbStore(machine->shared_tb_store_.get());
  }

  ExecutionOptions exec_opts{};
  exec_opts.dump_ir = cfg.debug.dump_ir;
  exec_opts.dump_asm = cfg.debug.dump_asm;
  exec_opts.trace_tb = machine->trace_tb_;
  exec_opts.trace_trap = machine->trace_trap_;
  exec_opts.enable_inline_stats = cfg.debug.enable_inline_stats;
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

  machine->harts_.reserve(cfg.platform.num_harts);
  for (uint32_t h = 0; h < cfg.platform.num_harts; ++h) {
    auto code_page_cb = [raw = machine.get(), h](uint64_t paddr) {
      raw->smp_->BroadcastCodePageWrite(paddr, static_cast<int32_t>(h));
    };

    auto hart = std::make_unique<HartContext>(h, machine->isa_, machine->helpers_,
                                              machine->board_->Bus(), code_page_cb, smp_mode);

    if (cfg.platform.exec_mode == MachineConfig::ExecMode::JIT) {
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

    hart->ResetToBoot(hart_boot, /*is_warm_reboot=*/false);

    machine->harts_.push_back(std::move(hart));
  }

  // 5. Optionally bind the all-stop multi-hart GDB RSP server across all harts.
  if (!cfg.debug.gdb_listen.empty()) {
    GdbHostHooks gdb_hooks{};
    gdb_hooks.step_one = [raw = machine.get()](HartContext& h, int& exit_code,
                                               bool& hit_watchpoint) {
      return raw->StepOneInstruction(h, exit_code, hit_watchpoint);
    };
    gdb_hooks.sync_irq_and_deliver = [raw = machine.get()](HartContext& h) {
      raw->board_->SyncHartIrqLines(h.hart_id, h.csrs);
      return raw->DeliverPendingIrq(h);
    };
    gdb_hooks.sigint_received = [raw = machine.get()]() { return raw->console_->SigintReceived(); };
    gdb_hooks.flush_all_jit = [raw = machine.get()]() {
      // Always invoked while all harts are parked at GDB's all-stop safepoint
      // (or before worker threads spawn), so flush `shared_tb_store_` directly
      // without re-entering `RunAtSafepoint`.
      if (raw->shared_tb_store_ != nullptr) {
        raw->shared_tb_store_->FlushAll();
      }
      for (auto& h : raw->harts_) {
        raw->smp_->FlushAllHartJit(*h);
      }
    };

    auto gdb_res = GdbSessionController::Create(
        machine->isa_, machine->logger_, machine->harts_, *machine->smp_, *machine->io_loop_,
        cfg.debug.gdb_listen, cfg.debug.gdb_wait, cfg.platform.no_reboot, cfg.runtime.max_insns,
        std::move(gdb_hooks));
    if (!gdb_res.IsOk()) {
      return gdb_res.GetStatus();
    }
    machine->gdb_ = std::move(gdb_res).Value();
  }

  return machine;
}

uint16_t Machine::GdbBoundPort() const noexcept {
  return gdb_ ? gdb_->BoundPort() : 0U;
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

Status Machine::ConfigureTracing() {
  const std::string_view spec(cfg_.debug.trace_channels);
  if (spec.empty()) {
    return Status::Ok();
  }

  size_t pos = 0U;
  while (true) {
    const size_t comma = spec.find(',', pos);
    const std::string_view token =
        (comma == std::string_view::npos) ? spec.substr(pos) : spec.substr(pos, comma - pos);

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
    } else {
      return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                            "Machine: invalid --trace channel '{}' (valid channels: tb, trap, "
                            "irq, all)",
                            token);
    }

    if (comma == std::string_view::npos) {
      break;
    }
    pos = comma + 1U;
  }

  return Status::Ok();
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

bool Machine::StepOneInstruction(HartContext& hart, int& exit_code, bool& hit_watchpoint) {
  const auto* bps = gdb_ ? gdb_->ActiveBreakpoints() : nullptr;
  hit_watchpoint = hart.engine->StepOne(hart, bps);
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
  if (cfg_.runtime.enable_htif && tohost_addr.has_value()) {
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

  if (cfg_.runtime.max_insns > 0ULL && smp_->TotalGuestInsns() >= cfg_.runtime.max_insns) {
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
  const HartBootParams hart_boot{
      .entry_pc = boot.entry_pc,
      .dtb_addr = boot.dtb_addr,
      .fw_dynamic_info_addr = boot.fw_dynamic_info_addr,
  };
  for (auto& hart : harts_) {
    smp_->FlushAllHartJit(*hart);
    hart->ResetToBoot(hart_boot, /*is_warm_reboot=*/true);
  }

  if (gdb_ != nullptr) {
    gdb_->ResetForWarmReboot();
  }
  smp_->PrepareForReboot();
  return Status::Ok();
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
      (cfg_.runtime.enable_htif && board_->BootInfo().tohost_addr.has_value())
          ? kHtifSliceBudget
          : kDefaultSliceBudget;

  // `ActiveBreakpoints()` is mutated strictly while all harts are parked at
  // GDB's all-stop safepoint, so every hart can probe it lock-free while running.
  const auto* const active_bps = (gdb_ != nullptr) ? gdb_->ActiveBreakpoints() : nullptr;

  auto has_external_wake_sources = [this]() -> bool {
    // Keep GDB and in-flight async VirtIO disk/fs I/O counted as live external
    // wake sources so headless guests parked in `WFI` while waiting for an
    // async completion IRQ never halt prematurely.
    return (io_loop_ != nullptr && io_loop_->HasActiveFdWatches()) ||
           (gdb_ != nullptr && gdb_->HasPollFd()) || board_->HasInFlightAsyncIo();
  };
  auto extra_wake_ready = [this, is_primary]() -> bool {
    return is_primary && gdb_ != nullptr && gdb_->IsWakeRequested();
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
    if (is_primary && gdb_ != nullptr && gdb_->PollPrimarySocket(hart)) {
      continue;
    }

    board_->SyncHartIrqLines(hart.hart_id, hart.csrs);
    (void)DeliverPendingIrq(hart);

    if (gdb_ != nullptr && active_bps != nullptr && active_bps->contains(hart.cpu.pc)) {
      if (const auto bp_reason = gdb_->BreakpointStopReason(hart.cpu.pc); bp_reason.has_value()) {
        gdb_->EnterStop(hart.hart_id, *bp_reason);
        continue;
      }
    }

    if (hart.env.wfi_requested) {
      const WfiOutcome wfi = smp_->HandleWfiIdle(hart, has_external_wake_sources, extra_wake_ready);
      if (wfi.external_wake && gdb_ != nullptr) {
        gdb_->MarkWfiInterrupted();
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
    if (cfg_.runtime.max_insns > 0ULL) {
      const uint64_t retired = smp_->TotalGuestInsns();
      if (retired >= cfg_.runtime.max_insns) {
        smp_->RequestStop(0);
        break;
      }
      slice_budget = std::min(slice_budget, cfg_.runtime.max_insns - retired);
    }

    const uint64_t slice_stop_epoch = (gdb_ != nullptr) ? gdb_->StopEpoch() : 0ULL;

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

    if (gdb_ != nullptr && slice_res.Value().hit_watchpoint) {
      const WatchpointHit hit = hart.env.gdb_watch_info;
      // If a sibling hart ran a GDB session while we were parked at
      // `CheckSafepoint()`, drop this potentially stale hit and let `pc`
      // re-execute cleanly on the next loop iteration.
      if (gdb_->StopEpoch() == slice_stop_epoch) {
        const GdbStopReason wp_reason =
            (hit.type == WatchpointType::WRITE)  ? GdbStopReason::WATCH_WRITE
            : (hit.type == WatchpointType::READ) ? GdbStopReason::WATCH_READ
                                                 : GdbStopReason::WATCH_ACCESS;
        gdb_->EnterStop(hart.hart_id, wp_reason, hit.addr, slice_stop_epoch);
      }
      continue;
    }

    if (gdb_ != nullptr && slice_res.Value().hit_breakpoint) {
      if (const auto bp_reason = gdb_->BreakpointStopReason(hart.cpu.pc); bp_reason.has_value()) {
        gdb_->EnterStop(hart.hart_id, *bp_reason);
      }
    }
  }

  return Status::Ok();
}

Result<int> Machine::Run() {
  smp_->ResetRunState();
  if (gdb_ != nullptr) {
    gdb_->ResetForRun();
  }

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
                              (cfg_.platform.console_mode == MachineConfig::ConsoleMode::VIRTIO ||
                               (cfg_.platform.console_mode == MachineConfig::ConsoleMode::AUTO &&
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
    if (gdb_ != nullptr) {
      gdb_->SyncWatch(false);
    }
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
    // Serve initial `--gdb` entry pause strictly BEFORE spawning secondary hart
    // threads so all harts start deterministically frozen at the entry PC.
    if (gdb_ != nullptr) {
      if (boot_idx == 0U && gdb_->WaitOnStart()) {
        gdb_->EnterInitialPause();
      } else {
        gdb_->SyncWatch(true);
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
        (cfg_.runtime.max_insns > 0ULL && smp_->TotalGuestInsns() >= cfg_.runtime.max_insns);
    const bool should_reboot = primary_st.IsOk() && !smp_->HasWorkerError() &&
                               !console_->SigintReceived() && !reached_insn_limit &&
                               smp_->RebootRequested() && !cfg_.platform.no_reboot;
    if (!should_reboot) {
      if (gdb_ != nullptr) {
        gdb_->NotifyExit(smp_->FinalExitCode());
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

  if (cfg_.debug.print_stats) {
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
