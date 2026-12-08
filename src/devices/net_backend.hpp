#pragma once

// =============================================================================
// devices/net_backend.hpp — Pluggable Layer-2 Ethernet Frame Backend Interface
// =============================================================================
//
// Decouples `VirtioNetBackend` (VirtIO-MMIO v2 queue/DMA framing in
// `prism_devices`) from concrete host network stacks (such as `UserNetBackend`
// backed by `libslirp` in `prism_net`, or deterministic in-memory loopback
// mocks in unit tests).
//
// THREADING CONTRACT:
// 1. `SendFrame()` may be invoked from any CPU hart thread while holding
//    `VirtioMmioDevice::mu_`. Implementations MUST be non-blocking and MUST
//    NOT re-enter `VirtioMmioDevice` synchronously on the caller's thread.
// 2. `Reset()` tears down dynamic guest-side networking state (e.g. active TCP
//    and UDP NAT flows on warm reboot) while preserving static host config
//    (such as bound `hostfwd` listening sockets). It MUST ONLY be called when
//    the owning `IoEventLoop` is stopped — NEVER from inside
//    `VirtioNetBackend::OnReset()`.
// =============================================================================

#include <cstdint>
#include <functional>
#include <span>

namespace prism {

// Abstract Layer-2 Ethernet frame transport plugged into `VirtioNetBackend`.
class NetBackend {
 public:
  using RxFrameCallback = std::function<void(std::span<const uint8_t> frame)>;

  virtual ~NetBackend() = default;

  // Binds the callback invoked whenever an inbound raw L2 Ethernet frame (no
  // `virtio_net_hdr`, no FCS) is ready for delivery to the guest NIC.
  virtual void SetRxCallback(RxFrameCallback cb) = 0;

  // Transmits one raw L2 Ethernet frame (>= 14 bytes, no `virtio_net_hdr`, no
  // FCS) emitted by the guest NIC. Must be non-blocking and thread-safe.
  virtual void SendFrame(std::span<const uint8_t> frame) = 0;

  // Resets dynamic guest networking state during warm reboot while preserving
  // static host listeners. Caller guarantees the owning `IoEventLoop` is stopped.
  virtual void Reset() = 0;
};

}  // namespace prism
