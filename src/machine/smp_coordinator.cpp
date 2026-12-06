// =============================================================================
// machine/smp_coordinator.cpp — Cross-Hart SMC Coherence & Unified WFI Idle
// =============================================================================

#include "machine/smp_coordinator.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <thread>
#include <utility>
#include <vector>

#include <spdlog/logger.h>

#include "core/csr.hpp"
#include "core/isa_config.hpp"
#include "debug/gdb_stub.hpp"
#include "machine/execution_engine.hpp"
#include "machine/hart_context.hpp"
#include "machine/host_console.hpp"
#include "machine/virt_board.hpp"

namespace prism {
namespace {

// Converts remaining timer ticks into a bounded host sleep slice (50 us..2 ms)
// in overflow-free 64-bit arithmetic so wall-clock WFI stays responsive to
// interactive stdin, GDB `Ctrl-C`, and remote IPIs.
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

}  // namespace

SmpCoordinator::SmpCoordinator(VirtBoard& board, const IsaConfig& isa,
                               std::vector<std::unique_ptr<HartContext>>& harts,
                               HostConsole& console, std::shared_ptr<spdlog::logger> logger)
    : board_(board), isa_(isa), harts_(harts), console_(console), logger_(std::move(logger)) {
  hart_next_timer_.fill(std::numeric_limits<uint64_t>::max());
}

void SmpCoordinator::ResetRunState() {
  stop_requested_.store(false, std::memory_order_release);
  final_exit_code_.store(0, std::memory_order_release);
  total_guest_insns_.store(0, std::memory_order_relaxed);
  has_worker_error_.store(false, std::memory_order_release);
  worker_error_ = Status::Ok();
  sleeping_harts_ = 0;
  hart_next_timer_.fill(std::numeric_limits<uint64_t>::max());
}

void SmpCoordinator::RequestStop(int exit_code) {
  bool expected = false;
  if (stop_requested_.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
    final_exit_code_.store(exit_code, std::memory_order_release);
  }

  if (harts_.size() > 1U) {
    NotifyWakeAll();
  }
}

bool SmpCoordinator::ShouldStop() const noexcept {
  return stop_requested_.load(std::memory_order_acquire) || console_.SigintReceived();
}

void SmpCoordinator::RecordWorkerError(const Status& st) {
  {
    std::lock_guard<std::mutex> lock(worker_error_mu_);
    if (!has_worker_error_.load(std::memory_order_relaxed)) {
      worker_error_ = st;
      has_worker_error_.store(true, std::memory_order_release);
    }
  }
  RequestStop(1);
}

void SmpCoordinator::NotifyWakeAll() {
  {
    std::lock_guard<std::mutex> lock(wake_mu_);
  }
  wake_cv_.notify_all();
}

void SmpCoordinator::AddRetiredInsns(HartContext& hart, uint64_t delta) noexcept {
  hart.stats.guest_insns += delta;
  if (harts_.size() > 1U) {
    total_guest_insns_.fetch_add(delta, std::memory_order_relaxed);
  } else {
    total_guest_insns_.store(hart.stats.guest_insns, std::memory_order_relaxed);
  }
}

void SmpCoordinator::MarkHartCodePage(HartContext& hart, Addr paddr) {
  const uint32_t self_bit = uint32_t{1} << hart.hart_id;
  if ((board_.Bus().CodePageHartMask(paddr) & self_bit) != 0U) {
    return;
  }

  const bool first_marker = board_.Bus().MarkCodePage(paddr, hart.hart_id);
  // Always clear our own SoftTLB `write_tag`s so any prior virtual alias on
  // this hart cannot bypass SMC detection on subsequent stores.
  hart.tlb.InvalidateAllWriteTags();

  if (first_marker && harts_.size() > 1U) {
    // Dekker wait-free shootdown: clear every remote hart's `write_tag` slots
    // across `seq_cst` fences BEFORE `TranslateBlock()` fetches guest bytes.
    ShootdownRemoteWriteTags(hart.hart_id);
  }
}

void SmpCoordinator::ShootdownRemoteWriteTags(uint32_t self_hart_id) {
  std::atomic_thread_fence(std::memory_order_seq_cst);
  for (const auto& other : harts_) {
    if (other->hart_id != self_hart_id) {
      other->tlb.InvalidateAllWriteTags();
    }
  }
  std::atomic_thread_fence(std::memory_order_seq_cst);
}

void SmpCoordinator::BroadcastCodePageWrite(uint64_t paddr, int32_t origin_hart_id) {
  const uint64_t page_base = paddr & ~kPageMask;
  const uint32_t mask = board_.Bus().CodePageHartMask(page_base);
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
      // Never mutate a remote hart's JIT cache or `CpuState::exec_budget`;
      // enqueue the physical page for drain on that hart's own thread (or via
      // `SyncAfterSlowStore` when `origin_hart_id == -1` from VirtIO DMA).
      {
        std::lock_guard<std::mutex> lock(hart->smc_mu);
        hart->pending_smc_pages.push_back(page_base);
      }
      hart->has_pending_smc.store(true, std::memory_order_release);
    }
  }
}

void SmpCoordinator::DrainPendingSmc(HartContext& hart) {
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

void SmpCoordinator::InvalidateHartCodePage(HartContext& hart, uint64_t page_base) {
  if (hart.engine != nullptr) {
    hart.engine->InvalidatePhysPage(hart, page_base);
  }

  // Unmark this hart's bit on `page_base` so physical pages freed by the OS and
  // reused for data/stack regain native SoftTLB write fast paths once no hart
  // holds compiled TBs on that page.
  board_.Bus().UnmarkCodePage(page_base, hart.hart_id);
  hart.cpu.exec_budget = 0;
}

void SmpCoordinator::FlushAllHartJit(HartContext& hart) {
  if (hart.engine != nullptr) {
    hart.engine->FlushAll(hart);
  }
  board_.Bus().ClearAllCodePages(hart.hart_id);
}

bool SmpCoordinator::ComputeNextTimerDeadline(HartContext& hart,
                                              uint64_t& next_timer_out) const noexcept {
  next_timer_out = std::numeric_limits<uint64_t>::max();
  const uint64_t mie = hart.csrs.Mie();
  const uint64_t now = board_.ClintDev().Mtime();

  if ((mie & csr::kIrqMtip) != 0ULL) {
    const uint64_t cmp = board_.ClintDev().Mtimecmp(hart.hart_id);
    // In wall-clock mode, `mtime` can cross `mtimecmp` between `SyncHartIrqLines`
    // and this check; signal an immediate wake rather than treating it as absent.
    if (cmp <= now) {
      return true;
    }
    next_timer_out = std::min(next_timer_out, cmp);
  }

  if (isa_.Has(IsaExt::SSTC) && (hart.csrs.Menvcfg() & csr::kMenvcfgStce) != 0ULL &&
      (mie & csr::kIrqStip) != 0ULL) {
    const uint64_t cmp = hart.csrs.Stimecmp();
    if (cmp <= now) {
      return true;
    }
    next_timer_out = std::min(next_timer_out, cmp);
  }

  return false;
}

WfiOutcome SmpCoordinator::HandleWfiIdle(HartContext& hart, GdbStub* gdb_stub) {
  board_.SyncHartIrqLines(hart.hart_id, hart.csrs);
  if (ShouldStop()) {
    hart.env.wfi_requested = false;
    return {.keep_running = false, .gdb_interrupted = false};
  }

  // Per RISC-V Privileged Spec §3.3.3, any locally-enabled interrupt wakes WFI
  // even when global `mstatus.MIE` / `sstatus.SIE` is cleared.
  if ((hart.csrs.EffectiveMip() & hart.csrs.Mie()) != 0ULL) {
    hart.env.wfi_requested = false;
    return {.keep_running = true, .gdb_interrupted = false};
  }

  uint64_t next_timer = std::numeric_limits<uint64_t>::max();
  if (ComputeNextTimerDeadline(hart, next_timer)) {
    board_.SyncHartIrqLines(hart.hart_id, hart.csrs);
    hart.env.wfi_requested = false;
    return {.keep_running = true, .gdb_interrupted = false};
  }

  if (harts_.size() == 1U) {
    return HandleWfiSingleHart(hart, next_timer, gdb_stub);
  }

  return HandleWfiMultiHart(hart, next_timer);
}

WfiOutcome SmpCoordinator::HandleWfiSingleHart(HartContext& hart, uint64_t next_timer,
                                               GdbStub* gdb_stub) {
  if (gdb_stub != nullptr && gdb_stub->PollRunning()) {
    // Handle any already-buffered `Ctrl-C` (`0x03`) or pending client accept
    // before sleeping inside `poll()`.
    hart.env.wfi_requested = false;
    return {.keep_running = true, .gdb_interrupted = true};
  }

  const bool can_poll_stdin = console_.CanPollStdin();
  const int gdb_fd = (gdb_stub != nullptr) ? gdb_stub->PollFd() : -1;
  if (!can_poll_stdin && gdb_fd < 0 && next_timer == std::numeric_limits<uint64_t>::max()) {
    if (logger_ != nullptr) {
      logger_->warn("WFI executed with no enabled timers or stdin source; halting");
    }
    return {.keep_running = false, .gdb_interrupted = false};
  }

  if (can_poll_stdin || gdb_fd >= 0) {
    const int timeout_ms = (next_timer == std::numeric_limits<uint64_t>::max()) ? 20 : 2;
    const ConsolePollResult poll_res = console_.PollWithExtraFd(
        gdb_fd, timeout_ms, [this](uint8_t b) { board_.Uart().PushRxByte(b); });

    // Check `exit_requested` before `extra_fd_ready`: `PollWithExtraFd` has
    // already consumed `Ctrl-A x` from stdin, so returning early on GDB
    // activity would silently discard the interactive exit request.
    if (poll_res.exit_requested) {
      return {.keep_running = false, .gdb_interrupted = false};
    }

    if (poll_res.extra_fd_ready && gdb_stub != nullptr && gdb_stub->PollRunning()) {
      hart.env.wfi_requested = false;
      return {.keep_running = true, .gdb_interrupted = true};
    }

    board_.SyncHartIrqLines(hart.hart_id, hart.csrs);
    if ((hart.csrs.EffectiveMip() & hart.csrs.Mie()) != 0ULL) {
      hart.env.wfi_requested = false;
      return {.keep_running = true, .gdb_interrupted = false};
    }
  }

  if (next_timer != std::numeric_limits<uint64_t>::max()) {
    Clint& clint = board_.ClintDev();
    if (clint.WallClockEnabled()) {
      // Wait for real wall-clock deadline (in small slices so stdin/GDB stay responsive).
      const uint64_t cur = clint.Mtime();
      if (next_timer > cur) {
        const uint64_t sleep_us = ComputeWallWfiWaitUs(next_timer - cur, clint.WallClockHz());
        std::this_thread::sleep_for(std::chrono::microseconds(sleep_us));
      }
      board_.SyncHartIrqLines(hart.hart_id, hart.csrs);
      if ((hart.csrs.EffectiveMip() & hart.csrs.Mie()) != 0ULL) {
        hart.env.wfi_requested = false;
      }
    } else {
      clint.AdvanceTo(next_timer);
      hart.env.wfi_requested = false;
    }
  }

  return {.keep_running = !ShouldStop(), .gdb_interrupted = false};
}

WfiOutcome SmpCoordinator::HandleWfiMultiHart(HartContext& hart, uint64_t next_timer) {
  const uint64_t mie = hart.csrs.Mie();
  const bool can_poll_stdin = console_.CanPollStdin();
  Clint& clint = board_.ClintDev();
  const Plic& plic = board_.PlicDev();

  auto has_enabled_wake = [&]() {
    if (ShouldStop()) {
      return true;
    }
    if (((mie & csr::kIrqMsip) != 0ULL) && clint.MsipPending(hart.hart_id)) {
      return true;
    }
    if (((mie & csr::kIrqMtip) != 0ULL) && clint.MtipPending(hart.hart_id)) {
      return true;
    }
    if (((mie & csr::kIrqMeip) != 0ULL) && plic.MeipPending(hart.hart_id)) {
      return true;
    }
    if (((mie & csr::kIrqSeip) != 0ULL) && plic.SeipPending(hart.hart_id)) {
      return true;
    }
    if (next_timer != std::numeric_limits<uint64_t>::max() && clint.Mtime() >= next_timer) {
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
        } else if (min_timer != std::numeric_limits<uint64_t>::max() && !clint.WallClockEnabled()) {
          clint.AdvanceTo(min_timer);
          wake_cv_.notify_all();
        } else if (min_timer != std::numeric_limits<uint64_t>::max()) {
          // Wall-clock mode: wait precisely for the earliest timer deadline or
          // an IPI/PLIC wakeup without warping `mtime` ahead.
          const uint64_t cur = clint.Mtime();
          const uint64_t ticks_left = (min_timer > cur) ? (min_timer - cur) : 0ULL;
          const uint64_t wait_us = ComputeWallWfiWaitUs(ticks_left, clint.WallClockHz());
          wake_cv_.wait_for(lock, std::chrono::microseconds(wait_us), has_enabled_wake);
        } else if (!can_poll_stdin) {
          --sleeping_harts_;
          hart_next_timer_[hart.hart_id] = std::numeric_limits<uint64_t>::max();
          lock.unlock();
          if (logger_ != nullptr) {
            logger_->warn("All harts executed WFI with no enabled timers or stdin source; halting");
          }
          RequestStop(0);
          return {.keep_running = false, .gdb_interrupted = false};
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
    if (console_.PollStdin(stdin_timeout_ms, [this](uint8_t b) { board_.Uart().PushRxByte(b); })) {
      RequestStop(0);
      return {.keep_running = false, .gdb_interrupted = false};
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
      if (min_timer != std::numeric_limits<uint64_t>::max() && !clint.WallClockEnabled()) {
        clint.AdvanceTo(min_timer);
        wake_cv_.notify_all();
      }
    }
  }

  board_.SyncHartIrqLines(hart.hart_id, hart.csrs);
  if ((hart.csrs.EffectiveMip() & hart.csrs.Mie()) != 0ULL) {
    hart.env.wfi_requested = false;
  }

  return {.keep_running = !ShouldStop(), .gdb_interrupted = false};
}

}  // namespace prism
