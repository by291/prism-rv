// =============================================================================
// devices/goldfish_rtc.cpp — QEMU `virt` Goldfish Real-Time Clock Implementation
// =============================================================================

#include "devices/goldfish_rtc.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <utility>

namespace prism {
namespace {

constexpr uint64_t kNsPerMs = 1'000'000ULL;

uint64_t DefaultHostUtcNowNs() noexcept {
  const auto now = std::chrono::system_clock::now().time_since_epoch();
  const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(now).count();
  return (ns > 0) ? static_cast<uint64_t>(ns) : 0ULL;
}

}  // namespace

GoldfishRtc::GoldfishRtc(Plic& plic, uint32_t irq, NowNsFn now_ns_fn)
    : plic_(plic), irq_(irq), now_ns_fn_(std::move(now_ns_fn)) {}

GoldfishRtc::~GoldfishRtc() {
  CancelTimerFn cancel_cb;
  uint64_t old_timer = 0ULL;
  {
    std::lock_guard<std::mutex> lock(mu_);
    ++alarm_generation_;
    alarm_running_ = false;
    old_timer = active_timer_id_;
    active_timer_id_ = 0ULL;
    cancel_cb = cancel_cb_;
  }

  if (cancel_cb && old_timer != 0ULL) {
    cancel_cb(old_timer);
  }
}

void GoldfishRtc::SetAlarmScheduler(ScheduleTimerFn schedule_cb, CancelTimerFn cancel_cb) {
  CancelTimerFn prev_cancel;
  uint64_t old_timer = 0ULL;

  {
    std::lock_guard<std::mutex> lock(mu_);
    prev_cancel = std::move(cancel_cb_);
    old_timer = active_timer_id_;
    active_timer_id_ = 0ULL;
    schedule_cb_ = std::move(schedule_cb);
    cancel_cb_ = std::move(cancel_cb);
  }

  if (prev_cancel && old_timer != 0ULL) {
    prev_cancel(old_timer);
  }
}

uint64_t GoldfishRtc::HostNowNsLocked() const {
  return now_ns_fn_ ? now_ns_fn_() : DefaultHostUtcNowNs();
}

uint64_t GoldfishRtc::CurrentGuestTimeNsLocked() const {
  const uint64_t host_ns = HostNowNsLocked();
  if (time_offset_ns_ >= 0) {
    return host_ns + static_cast<uint64_t>(time_offset_ns_);
  }

  const uint64_t neg = static_cast<uint64_t>(-(time_offset_ns_ + 1LL)) + 1ULL;
  return (host_ns > neg) ? (host_ns - neg) : 0ULL;
}

uint64_t GoldfishRtc::CurrentTimeNs() const {
  std::lock_guard<std::mutex> lock(mu_);
  return CurrentGuestTimeNsLocked();
}

void GoldfishRtc::UpdateIrqLocked() {
  // Strict lock hierarchy: `GoldfishRtc::mu_` -> `Plic::mu_`.
  plic_.SetIrq(irq_, irq_pending_ && irq_enabled_);
}

void GoldfishRtc::PrepareAlarmRescheduleLocked(PendingTimerAction& action) {
  // Cancel any previously armed host timer outside `mu_`.
  if (active_timer_id_ != 0ULL) {
    action.cancel_cb = cancel_cb_;
    action.cancel_id = active_timer_id_;
    active_timer_id_ = 0ULL;
  }

  ++alarm_generation_;
  if (!alarm_running_) {
    return;
  }

  const uint64_t now_ns = CurrentGuestTimeNsLocked();
  if (alarm_next_ns_ <= now_ns) {
    // Alarm deadline already passed: fire synchronously right now.
    alarm_running_ = false;
    irq_pending_ = true;
    UpdateIrqLocked();
    return;
  }

  if (schedule_cb_) {
    const uint64_t delta_ns = alarm_next_ns_ - now_ns;
    const uint64_t delay_ms = std::max<uint64_t>(1ULL, (delta_ns + kNsPerMs - 1ULL) / kNsPerMs);
    action.schedule_cb = schedule_cb_;
    action.schedule_delay_ms = delay_ms;
    action.schedule_generation = alarm_generation_;
    action.should_schedule = true;
  }
}

void GoldfishRtc::ExecuteTimerActionUnlocked(const PendingTimerAction& action) {
  if (action.cancel_cb && action.cancel_id != 0ULL) {
    action.cancel_cb(action.cancel_id);
  }

  if (!action.should_schedule || !action.schedule_cb) {
    return;
  }

  const uint64_t gen = action.schedule_generation;
  const uint64_t new_id =
      action.schedule_cb(action.schedule_delay_ms, [this, gen]() { OnAlarmTimerFired(gen); });
  if (new_id == 0ULL) {
    return;
  }

  // Record the timer ID only if this generation is still live; otherwise cancel
  // it immediately outside `mu_` so a superseded alarm never leaks.
  CancelTimerFn stale_cancel;
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (alarm_running_ && alarm_generation_ == gen && active_timer_id_ == 0ULL) {
      active_timer_id_ = new_id;
      return;
    }
    stale_cancel = cancel_cb_;
  }

  if (stale_cancel) {
    stale_cancel(new_id);
  }
}

void GoldfishRtc::OnAlarmTimerFired(uint64_t generation) {
  std::lock_guard<std::mutex> lock(mu_);
  if (!alarm_running_ || alarm_generation_ != generation) {
    return;
  }

  active_timer_id_ = 0ULL;
  alarm_running_ = false;
  irq_pending_ = true;
  UpdateIrqLocked();
}

uint64_t GoldfishRtc::Read(uint64_t offset, uint8_t size) {
  return ReadImpl(offset, size, /*side_effects=*/true);
}

uint64_t GoldfishRtc::Peek(uint64_t offset, uint8_t size) {
  return ReadImpl(offset, size, /*side_effects=*/false);
}

uint64_t GoldfishRtc::ReadImpl(uint64_t offset, uint8_t size, bool side_effects) {
  if (size != 4U || (offset & 3ULL) != 0ULL || offset >= kSize) {
    return 0ULL;
  }

  std::lock_guard<std::mutex> lock(mu_);

  switch (offset) {
    case kRegTimeLow: {
      const uint64_t now_ns = CurrentGuestTimeNsLocked();
      if (side_effects) {
        // Atomically latch the matching high 32 bits for the subsequent `TIME_HIGH` read.
        time_high_latch_ = static_cast<uint32_t>(now_ns >> 32);
      }
      return static_cast<uint64_t>(static_cast<uint32_t>(now_ns & 0xFFFF'FFFFULL));
    }

    case kRegTimeHigh:
      return static_cast<uint64_t>(time_high_latch_);

    case kRegAlarmLow:
      return static_cast<uint64_t>(static_cast<uint32_t>(alarm_next_ns_ & 0xFFFF'FFFFULL));

    case kRegAlarmHigh:
      return static_cast<uint64_t>(static_cast<uint32_t>(alarm_next_ns_ >> 32));

    case kRegIrqEnabled:
      return irq_enabled_ ? 1ULL : 0ULL;

    case kRegAlarmStatus:
      return alarm_running_ ? 1ULL : 0ULL;

    default:
      return 0ULL;
  }
}

void GoldfishRtc::Write(uint64_t offset, uint8_t size, uint64_t value) {
  if (size != 4U || (offset & 3ULL) != 0ULL || offset >= kSize) {
    return;
  }

  const uint32_t val32 = static_cast<uint32_t>(value);
  PendingTimerAction timer_action{};

  {
    std::lock_guard<std::mutex> lock(mu_);

    switch (offset) {
      case kRegTimeLow: {
        const uint64_t host_ns = HostNowNsLocked();
        const uint64_t cur_ns = CurrentGuestTimeNsLocked();
        const uint64_t next_ns = (cur_ns & 0xFFFF'FFFF'0000'0000ULL) | static_cast<uint64_t>(val32);
        time_offset_ns_ = static_cast<int64_t>(next_ns - host_ns);
        if (alarm_running_) {
          PrepareAlarmRescheduleLocked(timer_action);
        }
        break;
      }

      case kRegTimeHigh: {
        const uint64_t host_ns = HostNowNsLocked();
        const uint64_t cur_ns = CurrentGuestTimeNsLocked();
        const uint64_t next_ns =
            (cur_ns & 0x0000'0000'FFFF'FFFFULL) | (static_cast<uint64_t>(val32) << 32);
        time_offset_ns_ = static_cast<int64_t>(next_ns - host_ns);
        if (alarm_running_) {
          PrepareAlarmRescheduleLocked(timer_action);
        }
        break;
      }

      case kRegAlarmLow:
        alarm_next_ns_ = (alarm_next_ns_ & 0xFFFF'FFFF'0000'0000ULL) | static_cast<uint64_t>(val32);
        alarm_running_ = true;
        PrepareAlarmRescheduleLocked(timer_action);
        break;

      case kRegAlarmHigh:
        // Linux writes `ALARM_HIGH` before `ALARM_LOW`; arm only on `ALARM_LOW`.
        alarm_next_ns_ =
            (alarm_next_ns_ & 0x0000'0000'FFFF'FFFFULL) | (static_cast<uint64_t>(val32) << 32);
        break;

      case kRegIrqEnabled:
        irq_enabled_ = (val32 & 1U) != 0U;
        UpdateIrqLocked();
        break;

      case kRegClearAlarm:
        alarm_running_ = false;
        PrepareAlarmRescheduleLocked(timer_action);
        break;

      case kRegClearInterrupt:
        irq_pending_ = false;
        UpdateIrqLocked();
        break;

      default:
        break;
    }
  }

  ExecuteTimerActionUnlocked(timer_action);
}

void GoldfishRtc::Reset() {
  PendingTimerAction timer_action{};
  {
    std::lock_guard<std::mutex> lock(mu_);
    time_offset_ns_ = 0LL;
    time_high_latch_ = 0U;
    alarm_next_ns_ = 0ULL;
    alarm_running_ = false;
    irq_enabled_ = false;
    irq_pending_ = false;
    PrepareAlarmRescheduleLocked(timer_action);
    UpdateIrqLocked();
  }

  ExecuteTimerActionUnlocked(timer_action);
}

}  // namespace prism
