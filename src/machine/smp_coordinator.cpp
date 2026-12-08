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
#include "jit/shared_tb_store.hpp"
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
  PrepareForReboot();
  total_guest_insns_.store(0, std::memory_order_relaxed);
}

void SmpCoordinator::PrepareForReboot() {
  stop_requested_.store(false, std::memory_order_release);
  reboot_requested_.store(false, std::memory_order_release);
  final_exit_code_.store(0, std::memory_order_release);
  has_worker_error_.store(false, std::memory_order_release);
  worker_error_ = Status::Ok();
  sleeping_harts_ = 0;
  hart_next_timer_.fill(std::numeric_limits<uint64_t>::max());
  wfi_wake_epoch_.store(0ULL, std::memory_order_release);

  {
    std::lock_guard<std::mutex> lock(safepoint_mu_);
    safepoint_requested_.store(false, std::memory_order_release);
    total_active_harts_ = static_cast<uint32_t>(harts_.size());
    parked_harts_ = 0U;
  }
}

void SmpCoordinator::RequestStop(int exit_code) {
  bool expected = false;
  if (stop_requested_.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
    final_exit_code_.store(exit_code, std::memory_order_release);
  }

  // Wake any hart (single-hart or SMP) parked inside `HandleWfiIdle`.
  NotifyWakeAll();
}

void SmpCoordinator::RequestReboot() {
  // Publish `reboot_requested_` before asserting `stop_requested_` so any hart
  // or outer orchestration check that sees `StopRequested()` immediately sees
  // the reboot intent.
  reboot_requested_.store(true, std::memory_order_release);
  RequestStop(0);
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
  uint32_t mask = board_.Bus().CodePageHartMask(page_base);
  if (mask == 0U) {
    return;
  }

  if (shared_store_ != nullptr) {
    // Invalidate all shared TBs spanning `page_base` FIRST (unconditionally
    // advancing `SmcWriteSeq()` and clearing `kSharedCodePageBit`), then re-load
    // the per-hart mask so any sibling hart that marked `page_base` just before
    // invalidation is guaranteed to receive its pending `LocalVaddrCache` flush.
    (void)shared_store_->InvalidatePhysPage(page_base);
    mask = board_.Bus().CodePageHartMask(page_base);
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

void SmpCoordinator::CheckSafepoint() {
  if (!safepoint_requested_.load(std::memory_order_acquire)) {
    return;
  }

  std::unique_lock<std::mutex> lock(safepoint_mu_);
  if (!safepoint_requested_.load(std::memory_order_relaxed)) {
    return;
  }

  ++parked_harts_;
  safepoint_cv_.notify_all();
  safepoint_cv_.wait(lock,
                     [this]() { return !safepoint_requested_.load(std::memory_order_relaxed); });
  --parked_harts_;
}

void SmpCoordinator::EnterWfiSafepoint() {
  std::lock_guard<std::mutex> lock(safepoint_mu_);
  ++parked_harts_;
  safepoint_cv_.notify_all();
}

void SmpCoordinator::LeaveWfiSafepoint() {
  std::unique_lock<std::mutex> lock(safepoint_mu_);
  safepoint_cv_.wait(lock,
                     [this]() { return !safepoint_requested_.load(std::memory_order_relaxed); });
  --parked_harts_;
}

void SmpCoordinator::MarkHartExited() {
  std::lock_guard<std::mutex> lock(safepoint_mu_);
  if (total_active_harts_ > 0U) {
    --total_active_harts_;
  }
  safepoint_cv_.notify_all();
}

bool SmpCoordinator::RunAtSafepoint(const std::function<void()>& action, bool wake_wfi_after) {
  std::unique_lock<std::mutex> lock(safepoint_mu_);

  if (safepoint_requested_.load(std::memory_order_relaxed)) {
    // Another hart is already leading a safepoint flush or GDB pause: park as
    // a follower until the leader completes so we never double-flush or race.
    ++parked_harts_;
    safepoint_cv_.notify_all();
    safepoint_cv_.wait(lock,
                       [this]() { return !safepoint_requested_.load(std::memory_order_relaxed); });
    --parked_harts_;
    return false;
  }

  // Become the safepoint leader and wait until every active sibling hart is
  // parked in `CheckSafepoint`, `WFI`, or as a follower (or has exited).
  safepoint_requested_.store(true, std::memory_order_release);
  ++parked_harts_;
  safepoint_cv_.wait(lock, [this]() { return parked_harts_ >= total_active_harts_; });

  // Release `safepoint_mu_` while executing `action()` (keeping
  // `safepoint_requested_ == true` so no parked hart can resume) so long
  // blocking actions such as `GdbStub::ServeUntilResume()` never stall harts
  // transitioning from `WFI` into `LeaveWfiSafepoint()`.
  if (action) {
    lock.unlock();
    action();
    lock.lock();
  }

  safepoint_requested_.store(false, std::memory_order_release);
  --parked_harts_;
  safepoint_cv_.notify_all();
  lock.unlock();

  // Strictly outside `safepoint_mu_` (never nesting `safepoint_mu_` and
  // `wake_mu_`), bump `wfi_wake_epoch_` and wake all `WFI` sleepers so any
  // hart stepped or PC-modified by GDB exits `HandleWfiIdle` in 0 ms.
  if (wake_wfi_after) {
    wfi_wake_epoch_.fetch_add(1U, std::memory_order_acq_rel);
    NotifyWakeAll();
  }
  return true;
}

void SmpCoordinator::RequestSharedFlush() {
  if (shared_store_ == nullptr) {
    return;
  }

  (void)RunAtSafepoint([this]() {
    shared_store_->FlushAll();
    for (const auto& hart : harts_) {
      board_.Bus().ClearAllCodePages(hart->hart_id);
    }
  });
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

WfiOutcome SmpCoordinator::HandleWfiIdle(HartContext& hart,
                                         const std::function<bool()>& has_external_wake_sources,
                                         const std::function<bool()>& extra_wake_ready) {
  board_.SyncHartIrqLines(hart.hart_id, hart.csrs);
  if (ShouldStop()) {
    hart.env.wfi_requested = false;
    return {.keep_running = false, .external_wake = false};
  }

  if (extra_wake_ready && extra_wake_ready()) {
    hart.env.wfi_requested = false;
    return {.keep_running = true, .external_wake = true};
  }

  // Per RISC-V Privileged Spec §3.3.3, any locally-enabled interrupt wakes WFI
  // even when global `mstatus.MIE` / `sstatus.SIE` is cleared.
  if ((hart.csrs.EffectiveMip() & hart.csrs.Mie()) != 0ULL) {
    hart.env.wfi_requested = false;
    return {.keep_running = true, .external_wake = false};
  }

  uint64_t next_timer = std::numeric_limits<uint64_t>::max();
  if (ComputeNextTimerDeadline(hart, next_timer)) {
    board_.SyncHartIrqLines(hart.hart_id, hart.csrs);
    hart.env.wfi_requested = false;
    return {.keep_running = true, .external_wake = false};
  }

  const uint64_t mie = hart.csrs.Mie();
  const uint64_t wake_epoch = wfi_wake_epoch_.load(std::memory_order_acquire);
  Clint& clint = board_.ClintDev();
  const Plic& plic = board_.PlicDev();

  auto ext_sources_active = [&]() -> bool {
    return has_external_wake_sources && has_external_wake_sources();
  };

  auto has_enabled_wake = [&]() -> bool {
    if (ShouldStop() || SafepointRequested() ||
        wfi_wake_epoch_.load(std::memory_order_acquire) != wake_epoch) {
      return true;
    }
    if (extra_wake_ready && extra_wake_ready()) {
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

  // Count this hart as parked for global safepoints BEFORE acquiring `wake_mu_`
  // and leave the safepoint AFTER releasing `wake_mu_`, keeping `safepoint_mu_`
  // and `wake_mu_` 100% disjoint (mathematically deadlock-free).
  struct WfiSafepointGuard {
    SmpCoordinator& self;
    explicit WfiSafepointGuard(SmpCoordinator& s) : self(s) { self.EnterWfiSafepoint(); }
    ~WfiSafepointGuard() { self.LeaveWfiSafepoint(); }
  };

  {
    WfiSafepointGuard safepoint_guard(*this);
    std::unique_lock<std::mutex> lock(wake_mu_);
    hart_next_timer_[hart.hart_id] = next_timer;
    ++sleeping_harts_;

    if (!has_enabled_wake()) {
      if (sleeping_harts_ == harts_.size()) {
        // Every hart (including the sole hart when `--smp 1`) is simultaneously
        // parked in `WFI`: compute the earliest pending timer across all harts.
        uint64_t min_timer = std::numeric_limits<uint64_t>::max();
        for (size_t i = 0U; i < harts_.size(); ++i) {
          min_timer = std::min(min_timer, hart_next_timer_[i]);
        }

        const bool has_ext = ext_sources_active();
        if (min_timer == std::numeric_limits<uint64_t>::max() && !has_ext) {
          --sleeping_harts_;
          hart_next_timer_[hart.hart_id] = std::numeric_limits<uint64_t>::max();
          lock.unlock();
          if (logger_ != nullptr) {
            logger_->warn("WFI executed with no enabled timers or host wake sources; halting");
          }
          RequestStop(0);
          return {.keep_running = false, .external_wake = false};
        }

        if (clint.WallClockEnabled()) {
          // Wall-clock mode (Linux): wait for real time or any async I/O / IRQ
          // wakeup without warping `mtime` ahead.
          uint64_t wait_us = 10'000ULL;
          if (min_timer != std::numeric_limits<uint64_t>::max()) {
            const uint64_t cur = clint.Mtime();
            const uint64_t ticks_left = (min_timer > cur) ? (min_timer - cur) : 0ULL;
            wait_us = ComputeWallWfiWaitUs(ticks_left, clint.WallClockHz());
          }
          wake_cv_.wait_for(lock, std::chrono::microseconds(wait_us), [&]() {
            return has_enabled_wake() ||
                   (min_timer == std::numeric_limits<uint64_t>::max() && !ext_sources_active());
          });
        } else if (min_timer != std::numeric_limits<uint64_t>::max()) {
          // Instruction-tick mode (`xv6` / bare metal): when interactive host
          // sources are active, pause briefly so idle guests stay responsive
          // without burning 100% CPU before advancing virtual `mtime`.
          if (has_ext) {
            wake_cv_.wait_for(lock, std::chrono::milliseconds(2), has_enabled_wake);
          }
          if (!has_enabled_wake() && sleeping_harts_ == harts_.size()) {
            clint.AdvanceTo(min_timer);
            wake_cv_.notify_all();
          }
        } else {
          // No timer armed, but external host wake sources are active: wait
          // until an IRQ, stop signal, GDB wakeup, or source EOF arrives.
          wake_cv_.wait_for(lock, std::chrono::milliseconds(10),
                            [&]() { return has_enabled_wake() || !ext_sources_active(); });
        }
      } else {
        // At least one sibling hart is actively running; honor this hart's own
        // pending `MTIP`/`STIP` deadline instead of sleeping a flat 2 ms so
        // short SMP timers (`hrtimer`, `usleep`, RCU sync) never oversleep.
        uint64_t wait_us = 2000ULL;
        if (clint.WallClockEnabled() && next_timer != std::numeric_limits<uint64_t>::max()) {
          const uint64_t cur = clint.Mtime();
          const uint64_t ticks_left = (next_timer > cur) ? (next_timer - cur) : 0ULL;
          wait_us = ComputeWallWfiWaitUs(ticks_left, clint.WallClockHz());
        }
        wake_cv_.wait_for(lock, std::chrono::microseconds(wait_us), has_enabled_wake);
      }
    }

    --sleeping_harts_;
    hart_next_timer_[hart.hart_id] = std::numeric_limits<uint64_t>::max();
  }

  const bool ext_woke = extra_wake_ready && extra_wake_ready();
  board_.SyncHartIrqLines(hart.hart_id, hart.csrs);
  if (ext_woke || (hart.csrs.EffectiveMip() & hart.csrs.Mie()) != 0ULL) {
    hart.env.wfi_requested = false;
  }

  return {.keep_running = !ShouldStop(), .external_wake = ext_woke};
}

}  // namespace prism
