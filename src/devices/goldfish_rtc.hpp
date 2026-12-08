#pragma once

// =============================================================================
// devices/goldfish_rtc.hpp — QEMU `virt` Goldfish Real-Time Clock (RTC)
// =============================================================================
//
// Models the QEMU `virt` Goldfish RTC mapped at `0x0010_1000` (4 KiB, PLIC
// IRQ 11, DTB `google,goldfish-rtc`), compatible with upstream Linux's built-in
// `drivers/rtc/rtc-goldfish.c` (`CONFIG_RTC_DRV_GOLDFISH=y` +
// `CONFIG_RTC_HCTOSYS=y`):
//   - `0x00` `TIME_LOW` (R/W): reading atomically latches the high 32 bits of
//     current UTC nanoseconds since Unix epoch into `time_high_latch_` and
//     returns the low 32 bits; writing updates the low 32 bits via offset.
//   - `0x04` `TIME_HIGH` (R/W): returns latched high 32 bits; writing updates
//     the high 32 bits via offset.
//   - `0x08` `ALARM_LOW` (R/W): updates low 32 bits of alarm timestamp and arms
//     the alarm (firing immediately if `<= now`, else via optional host timer).
//   - `0x0C` `ALARM_HIGH` (R/W): updates high 32 bits of alarm timestamp.
//   - `0x10` `IRQ_ENABLED` (R/W): bit 0 enables PLIC IRQ assertion.
//   - `0x14` `CLEAR_ALARM` (W): disarms any pending alarm and cancels host timer.
//   - `0x18` `ALARM_STATUS` (R): bit 0 reflects whether an alarm is currently armed.
//   - `0x1C` `CLEAR_INTERRUPT` (W): clears `irq_pending_` and lowers PLIC IRQ.
//
// CONCURRENCY & LOCK HIERARCHY:
// 1. `GoldfishRtc::mu_` -> leaf `Plic::mu_` (never reversed).
// 2. Host alarm timer scheduling/cancellation callbacks (`schedule_cb_` /
//    `cancel_cb_`) are ALWAYS invoked strictly OUTSIDE `GoldfishRtc::mu_` so
//    synchronous `IoEventLoop::RemoveTimer()` barriers can never deadlock with
//    an in-flight alarm callback acquiring `GoldfishRtc::mu_`.
// 3. `pending_timer_ops_` + `timer_op_cv_` form a drain barrier for in-flight
//    out-of-lock timer actions, and each `PendingTimerAction` pairs `schedule_cb`
//    with its matching `schedule_cancel_cb` so `SetAlarmScheduler` and
//    `~GoldfishRtc()` wait for in-flight schedules and never leak stale timers.
// =============================================================================

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>

#include "devices/device.hpp"
#include "devices/plic.hpp"
#include "devices/virt_map.hpp"

namespace prism {

// QEMU `virt`-compatible Goldfish Real-Time Clock (`0x0010_1000`, PLIC IRQ 11).
class GoldfishRtc final : public Device {
 public:
  static constexpr uint64_t kBaseAddr = virt_map::kGoldfishRtcBase;
  static constexpr uint64_t kSize = virt_map::kGoldfishRtcSize;
  static constexpr uint32_t kDefaultIrq = virt_map::kGoldfishRtcIrq;

  // Goldfish RTC 32-bit register offsets (Linux `drivers/rtc/rtc-goldfish.c`).
  static constexpr uint64_t kRegTimeLow = 0x00ULL;
  static constexpr uint64_t kRegTimeHigh = 0x04ULL;
  static constexpr uint64_t kRegAlarmLow = 0x08ULL;
  static constexpr uint64_t kRegAlarmHigh = 0x0CULL;
  static constexpr uint64_t kRegIrqEnabled = 0x10ULL;
  static constexpr uint64_t kRegClearAlarm = 0x14ULL;
  static constexpr uint64_t kRegAlarmStatus = 0x18ULL;
  static constexpr uint64_t kRegClearInterrupt = 0x1CULL;

  // Maximum single host timer delay (1 day) so far-future guest alarms (e.g.
  // `UINT64_MAX`) never overflow host `steady_clock::time_point` calculations;
  // clamped timers re-arm automatically until guest UTC time reaches the target.
  static constexpr uint64_t kMaxTimerDelayMs = 24ULL * 60ULL * 60ULL * 1000ULL;

  using NowNsFn = std::function<uint64_t()>;
  using ScheduleTimerFn = std::function<uint64_t(uint64_t delay_ms, std::function<void()> on_fire)>;
  using CancelTimerFn = std::function<void(uint64_t timer_id)>;

  explicit GoldfishRtc(Plic& plic, uint32_t irq = kDefaultIrq, NowNsFn now_ns_fn = {});
  ~GoldfishRtc() override;

  GoldfishRtc(const GoldfishRtc&) = delete;
  GoldfishRtc& operator=(const GoldfishRtc&) = delete;

  // Wires host alarm scheduling/cancellation callbacks (e.g. backed by
  // `IoEventLoop`). Pass empty callbacks to detach before tearing down the loop.
  void SetAlarmScheduler(ScheduleTimerFn schedule_cb, CancelTimerFn cancel_cb);

  // Returns the current guest UTC time in nanoseconds since the Unix epoch.
  uint64_t CurrentTimeNs() const;

  uint64_t Read(uint64_t offset, uint8_t size) override;
  uint64_t Peek(uint64_t offset, uint8_t size) override;
  void Write(uint64_t offset, uint8_t size, uint64_t value) override;
  void Reset() override;

 private:
  struct PendingTimerAction {
    CancelTimerFn cancel_cb;
    uint64_t cancel_id = 0ULL;
    ScheduleTimerFn schedule_cb;
    CancelTimerFn schedule_cancel_cb;
    uint64_t schedule_delay_ms = 0ULL;
    uint64_t schedule_generation = 0ULL;
    bool should_schedule = false;
    bool schedule_clamped = false;

    bool HasWork() const noexcept {
      return (cancel_cb && cancel_id != 0ULL) || (should_schedule && schedule_cb);
    }
  };

  uint64_t HostNowNsLocked() const;
  uint64_t CurrentGuestTimeNsLocked() const;
  uint64_t ReadImpl(uint64_t offset, uint8_t size, bool side_effects);
  void PrepareAlarmRescheduleLocked(PendingTimerAction& action);
  void ExecuteTimerActionUnlocked(const PendingTimerAction& action);
  void OnAlarmTimerFired(uint64_t generation, bool clamped);
  void UpdateIrqLocked();

  Plic& plic_;
  uint32_t irq_ = kDefaultIrq;
  NowNsFn now_ns_fn_;

  mutable std::mutex mu_;
  ScheduleTimerFn schedule_cb_;
  CancelTimerFn cancel_cb_;

  int64_t time_offset_ns_ = 0LL;
  uint32_t time_high_latch_ = 0U;
  uint64_t alarm_next_ns_ = 0ULL;
  bool alarm_running_ = false;
  bool irq_enabled_ = false;
  bool irq_pending_ = false;

  uint64_t alarm_generation_ = 0ULL;
  uint64_t active_timer_id_ = 0ULL;
  size_t pending_timer_ops_ = 0U;
  std::condition_variable timer_op_cv_;
};

}  // namespace prism
