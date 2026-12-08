#pragma once

// =============================================================================
// machine/smp_coordinator.hpp — Multi-Hart SMC Coherence, WFI, & Lifecycle
// =============================================================================
//
// Centralizes all cross-hart coordination previously embedded in `Machine`:
//   - Wait-free Dekker self-modifying-code (SMC) coherence: per-page hart
//     bitmask marking, remote `SoftTlbEntry::write_tag` shootdowns across
//     `seq_cst` fences, per-hart pending SMC queues, and local invalidation.
//   - Unified `HandleWfiIdle` covering both single-hart (with optional GDB
//     socket multiplexing) and multi-hart (`condition_variable` barrier,
//     earliest-timer advancement, and Hart 0 stdin polling) without duplicating
//     CLINT/`Sstc` deadline or wall-clock sleep logic.
//   - Atomic stop flag, exit code, retired-instruction accounting, and worker
//     thread error capture.
// =============================================================================

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <vector>

#include "core/status.hpp"
#include "core/types.hpp"
#include "devices/virt_map.hpp"

namespace spdlog {
class logger;
}  // namespace spdlog

namespace prism {

struct HartContext;
class HostConsole;
class IsaConfig;
class SharedTbStore;
class VirtBoard;

// Outcome of one `WFI` idle pass on a hart.
struct WfiOutcome {
  bool keep_running = true;    // `false` signals clean halt/exit for this hart.
  bool external_wake = false;  // `true` when `extra_wake_ready()` broke `WFI` (e.g. GDB).
};

// Coordinates cross-hart SMC coherence, `WFI` sleep/wake, and shutdown state.
class SmpCoordinator {
 public:
  SmpCoordinator(VirtBoard& board, const IsaConfig& isa,
                 std::vector<std::unique_ptr<HartContext>>& harts, HostConsole& console,
                 std::shared_ptr<spdlog::logger> logger);

  SmpCoordinator(const SmpCoordinator&) = delete;
  SmpCoordinator& operator=(const SmpCoordinator&) = delete;

  // Attaches the machine-owned `SharedTbStore` used when `--smp > 1`.
  void AttachSharedTbStore(SharedTbStore* shared_store) noexcept { shared_store_ = shared_store; }

  // Resets all per-run stop, reboot, error, counter, and WFI coordination state.
  void ResetRunState();

  // Resets stop, reboot, error, and WFI state between warm-reboot passes while
  // preserving `total_guest_insns_` so `--max-insns` and `--stats` accumulate
  // monotonically across reboots within a single `Machine::Run()`.
  void PrepareForReboot();

  // Signals global machine termination with `exit_code` (first caller wins)
  // and wakes any harts sleeping inside multi-hart `WFI`.
  void RequestStop(int exit_code);

  // Requests a warm machine reboot: latches `reboot_requested_` before calling
  // `RequestStop(0)` so all harts exit their current execution pass cleanly.
  void RequestReboot();

  bool StopRequested() const noexcept { return stop_requested_.load(std::memory_order_acquire); }
  bool RebootRequested() const noexcept {
    return reboot_requested_.load(std::memory_order_acquire);
  }
  const std::atomic<bool>* StopRequestedFlag() const noexcept { return &stop_requested_; }
  int FinalExitCode() const noexcept { return final_exit_code_.load(std::memory_order_acquire); }

  // Returns `true` when either an internal stop or host `SIGINT` was requested.
  bool ShouldStop() const noexcept;

  // Captures the first non-OK worker status and requests global shutdown.
  void RecordWorkerError(const Status& st);
  bool HasWorkerError() const noexcept { return has_worker_error_.load(std::memory_order_acquire); }
  const Status& WorkerError() const noexcept { return worker_error_; }

  // Wakes all harts currently parked inside `wake_cv_` (called on CLINT IPI / PLIC IRQ).
  void NotifyWakeAll();

  uint64_t TotalGuestInsns() const noexcept {
    return total_guest_insns_.load(std::memory_order_relaxed);
  }

  // Updates per-hart and aggregate retired guest instruction counters.
  void AddRetiredInsns(HartContext& hart, uint64_t delta) noexcept;

  // Cross-hart SMC coherence & per-hart JIT invalidation protocol.
  void MarkHartCodePage(HartContext& hart, Addr paddr);
  void ShootdownRemoteWriteTags(uint32_t self_hart_id);
  void BroadcastCodePageWrite(uint64_t paddr, int32_t origin_hart_id);
  void DrainPendingSmc(HartContext& hart);
  void InvalidateHartCodePage(HartContext& hart, uint64_t page_base);
  void FlushAllHartJit(HartContext& hart);

  // Deadlock-free global safepoint barrier for shared `CodeCache` resets and
  // multi-hart GDB all-stop pauses. `safepoint_mu_` is NEVER nested with
  // `wake_mu_` or `SharedTbStore::mu_`, and is unlocked while `action()` runs
  // (with `safepoint_requested_ == true`) so blocking GDB sessions never stall
  // sibling WFI transitions. Setting `wake_wfi_after = true` bumps
  // `wfi_wake_epoch_` and calls `NotifyWakeAll()` after releasing the barrier
  // so GDB-stepped or PC-redirected WFI harts resume immediately.
  bool SafepointRequested() const noexcept {
    return safepoint_requested_.load(std::memory_order_acquire);
  }
  void CheckSafepoint();
  void MarkHartExited();
  bool RunAtSafepoint(const std::function<void()>& action, bool wake_wfi_after = false);
  void RequestSharedFlush();

  // Unified single-hart and multi-hart `WFI` idle handler backed by `wake_cv_`.
  // `has_external_wake_sources` reports whether host I/O sources (such as open
  // stdin, GDB, or async VirtIO sockets) can still wake an idle guest with no
  // armed timers; `extra_wake_ready` signals non-IRQ wakeups (such as GDB).
  WfiOutcome HandleWfiIdle(HartContext& hart,
                           const std::function<bool()>& has_external_wake_sources = {},
                           const std::function<bool()>& extra_wake_ready = {});

 private:
  // Computes the earliest enabled timer deadline (`MTIP` or `Sstc` `STIP`) for
  // `hart`. Returns `true` if a deadline is already `<= mtime` (immediate wake).
  bool ComputeNextTimerDeadline(HartContext& hart, uint64_t& next_timer_out) const noexcept;

  // Marks/unmarks a hart sleeping inside `HandleWfiIdle` as parked for global
  // safepoints without ever nesting `safepoint_mu_` with `wake_mu_`.
  void EnterWfiSafepoint();
  void LeaveWfiSafepoint();

  VirtBoard& board_;
  const IsaConfig& isa_;
  std::vector<std::unique_ptr<HartContext>>& harts_;
  HostConsole& console_;
  std::shared_ptr<spdlog::logger> logger_;
  SharedTbStore* shared_store_ = nullptr;

  std::mutex wake_mu_;
  std::condition_variable wake_cv_;
  uint32_t sleeping_harts_ = 0;
  std::array<uint64_t, virt_map::kMaxHarts> hart_next_timer_{};
  std::atomic<uint64_t> wfi_wake_epoch_{0ULL};

  std::mutex safepoint_mu_;
  std::condition_variable safepoint_cv_;
  std::atomic<bool> safepoint_requested_{false};
  uint32_t total_active_harts_ = 0;
  uint32_t parked_harts_ = 0;

  std::atomic<bool> stop_requested_{false};
  std::atomic<bool> reboot_requested_{false};
  std::atomic<int> final_exit_code_{0};
  std::atomic<uint64_t> total_guest_insns_{0};

  std::mutex worker_error_mu_;
  std::atomic<bool> has_worker_error_{false};
  Status worker_error_ = Status::Ok();
};

}  // namespace prism
