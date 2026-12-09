#pragma once

// =============================================================================
// machine/gdb_session_controller.hpp — Multi-Hart All-Stop GDB Session Control
// =============================================================================
//
// Owns the GDB Remote Serial Protocol (RSP) server (`GdbStub`), multi-hart
// target adapter (`MachineGdbAdapter`), `IoEventLoop` socket readiness watch,
// and cross-hart all-stop safepoint coordination previously embedded in
// `Machine`.
//
// CONCURRENCY & LIFETIME INVARIANTS:
// 1. RAII watch detachment: `~GdbSessionController()` calls `SyncWatch(false)`
//    strictly BEFORE `stub_` destroys and closes `listen_fd_`/`client_fd_`,
//    guaranteeing `IoEventLoop` never holds a stale file descriptor.
// 2. Non-consuming WFI predicate: `IsWakeRequested()` performs a strictly
//    non-consuming acquire load for `SmpCoordinator::HandleWfiIdle()`'s
//    condition-variable predicate; only `PollPrimarySocket()` consumes the flag
//    via `ConsumeWakeRequested()`.
// 3. Safepoint-only mutation: breakpoints, watchpoints, and stop-session state
//    mutate strictly while all harts are parked at `SmpCoordinator`'s global
//    safepoint (or before worker threads spawn), allowing running harts to
//    probe `ActiveBreakpoints()` lock-free.
//
// HEADER HYGIENE: forward-declares `spdlog::logger`, `IoEventLoop`, `GdbStub`,
// `MachineGdbAdapter`, `SmpCoordinator`, and `HartContext` — never pulls
// `<spdlog/...>`, `VirtBoard`, `HostConsole`, `SharedTbStore`, or
// `MachineConfig` into callers.
// =============================================================================

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string_view>
#include <unordered_set>
#include <vector>

#include "core/status.hpp"
#include "core/types.hpp"
#include "debug/gdb_target.hpp"

namespace spdlog {
class logger;
}  // namespace spdlog

namespace prism {

class GdbStub;
struct HartContext;
class IoEventLoop;
class IsaConfig;
class MachineGdbAdapter;
class SmpCoordinator;

// Narrow host callbacks isolating `GdbSessionController` from `Machine`,
// `VirtBoard`, `HostConsole`, and `SharedTbStore`.
struct GdbHostHooks {
  // Executes one instruction on `hart`, populating `exit_code` and
  // `hit_watchpoint`. Returns `true` when the machine should terminate.
  std::function<bool(HartContext&, int& exit_code, bool& hit_watchpoint)> step_one;

  // Synchronizes CLINT/PLIC IRQ lines into `hart` and delivers any pending
  // interrupt, returning `true` iff a trap was taken (checked before `STEP`
  // when not stepping over a reported pre-access watchpoint).
  std::function<bool(HartContext&)> sync_irq_and_deliver;

  // Returns `true` if host `SIGINT` has been observed so blocking RSP waits abort.
  std::function<bool()> sigint_received;

  // Flushes `SharedTbStore` and every hart's JIT cache (invoked strictly inside
  // GDB's global safepoint or initial entry pause on breakpoint mutations).
  std::function<void()> flush_all_jit;
};

// Coordinates multi-hart GDB all-stop debugging sessions, socket wakeups,
// breakpoints/watchpoints, and exit notifications for a `Machine`.
class GdbSessionController {
 public:
  // Creates the multi-hart `MachineGdbAdapter`, binds `GdbStub` on
  // `listen_addr`, and wires read-only watchpoint vector pointers into every
  // `HartContext::{mmu,env}`.
  static Result<std::unique_ptr<GdbSessionController>> Create(
      const IsaConfig& isa, std::shared_ptr<spdlog::logger> logger,
      std::vector<std::unique_ptr<HartContext>>& harts, SmpCoordinator& smp, IoEventLoop& io_loop,
      std::string_view listen_addr, bool wait_on_start, bool no_reboot, uint64_t max_insns,
      GdbHostHooks hooks);

  // Detaches any armed fd watch from `io_loop_` and clears watchpoint pointers
  // on all harts strictly BEFORE `stub_` closes its sockets and `adapter_` is
  // destroyed.
  ~GdbSessionController();

  GdbSessionController(const GdbSessionController&) = delete;
  GdbSessionController& operator=(const GdbSessionController&) = delete;

  // Returns the bound TCP port (useful when `listen_addr` requested port `0`).
  uint16_t BoundPort() const noexcept;

  // Returns `true` when `--gdb` should pause all harts at the entry PC on boot.
  bool WaitOnStart() const noexcept { return wait_on_start_; }

  // Resets per-run wake, WFI-interrupt, stop-epoch, and exit-notification state.
  void ResetForRun() noexcept;

  // Resets wake, WFI-interrupt, and exit-notification state across a warm
  // reboot while keeping the live TCP session, breakpoints, and stop epoch.
  void ResetForWarmReboot() noexcept;

  // Arms (`arm == true`) or synchronously detaches (`arm == false`) the
  // one-shot `IoEventLoop` readiness watch for the active GDB socket fd.
  void SyncWatch(bool arm);

  // Returns the lock-free readable breakpoint PC set (mutated strictly inside
  // GDB safepoints), or `nullptr` if unavailable.
  const std::unordered_set<Addr>* ActiveBreakpoints() const noexcept;

  // Classifies an active breakpoint at `pc` as `SW_BREAK` or `HW_BREAK`, or
  // returns `std::nullopt` if `pc` is not currently an active breakpoint.
  std::optional<GdbStopReason> BreakpointStopReason(Addr pc) const noexcept;

  // Returns `true` while the stub owns a valid listening or client socket fd.
  bool HasPollFd() const noexcept;

  // Non-consuming acquire load checked by `SmpCoordinator::HandleWfiIdle()`'s
  // condition-variable predicate so wakeups are never lost before polling.
  bool IsWakeRequested() const noexcept {
    return gdb_wake_requested_.load(std::memory_order_acquire);
  }

  // Atomically consumes a pending socket wake notification on the primary hart.
  bool ConsumeWakeRequested() noexcept {
    return gdb_wake_requested_.exchange(false, std::memory_order_acq_rel);
  }

  // Atomically consumes or records an external WFI interruption on the primary hart.
  bool ConsumeWfiInterrupted() noexcept {
    return gdb_wfi_interrupted_.exchange(false, std::memory_order_acq_rel);
  }
  void MarkWfiInterrupted() noexcept {
    gdb_wfi_interrupted_.store(true, std::memory_order_release);
  }

  // Monotonically increasing epoch bumped on every interactive GDB stop so
  // sibling harts drop stale pre-safepoint watchpoint or `Ctrl-C` wakeups.
  uint64_t StopEpoch() const noexcept { return gdb_stop_epoch_.load(std::memory_order_acquire); }

  // Returns `true` when machine exit should emit a `W<exit_code>` packet
  // (suppressed across warm reboots so the GDB session stays attached).
  bool ShouldNotifyExit() const noexcept;

  // Sends `W<exit_code>` to a connected client at most once per boot pass.
  void NotifyExit(int exit_code);

  // Serves the initial `--gdb` entry pause on Hart 0 before spawning workers.
  void EnterInitialPause();

  // Services pending GDB socket readiness (`Ctrl-C`, late attach, or abrupt
  // disconnect) on the primary hart. Returns `true` when a stop or disconnect
  // was handled and the caller should restart its hart loop iteration.
  bool PollPrimarySocket(HartContext& hart);

  // Coordinates an all-stop global safepoint for a GDB interrupt, watchpoint,
  // or breakpoint stop originating on `hart_id`.
  void EnterStop(uint32_t hart_id, GdbStopReason reason, Addr watch_addr = 0ULL,
                 uint64_t expected_stop_epoch = 0ULL);

  // Runs the interactive RSP stop/step/continue loop while all harts are parked
  // inside GDB's global safepoint (or initial entry pause).
  void ServeSession(uint32_t initial_stop_hart, GdbStopReason initial_reason,
                    Addr initial_watch_addr = 0ULL);

  // Clears breakpoints/watchpoints and re-arms `listen_fd_` inside a global
  // safepoint after an abrupt client disconnect while harts were running.
  void ClearBreakpointsAtSafepoint();

 private:
  GdbSessionController(const IsaConfig& isa, std::shared_ptr<spdlog::logger> logger,
                       std::vector<std::unique_ptr<HartContext>>& harts, SmpCoordinator& smp,
                       IoEventLoop& io_loop, bool wait_on_start, bool no_reboot, uint64_t max_insns,
                       GdbHostHooks hooks);

  const IsaConfig& isa_;
  std::shared_ptr<spdlog::logger> logger_;
  std::vector<std::unique_ptr<HartContext>>& harts_;
  SmpCoordinator& smp_;
  IoEventLoop& io_loop_;
  bool wait_on_start_ = true;
  bool no_reboot_ = false;
  uint64_t max_insns_ = 0ULL;
  GdbHostHooks hooks_;

  // Declared strictly as `adapter_` before `stub_` so reverse destruction tears
  // down `stub_` (which holds a `GdbTarget&` reference to `*adapter_`) first.
  std::unique_ptr<MachineGdbAdapter> adapter_;
  std::unique_ptr<GdbStub> stub_;

  std::atomic<bool> gdb_wake_requested_{false};
  std::atomic<bool> gdb_wfi_interrupted_{false};
  std::atomic<uint64_t> gdb_stop_epoch_{0ULL};
  std::atomic<bool> gdb_exit_notified_{false};
  uint64_t gdb_watch_id_ = 0ULL;
  int watched_gdb_fd_ = -1;
};

}  // namespace prism
