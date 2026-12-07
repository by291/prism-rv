#pragma once

// =============================================================================
// devices/virtio_fs.hpp — VirtIO-MMIO v2 Filesystem Device Backend (VirtIO 1.2)
// =============================================================================
//
// Implements the VirtIO 1.2 §5.11 filesystem peripheral (`DeviceID = 26`,
// mounted in QEMU `virt` Slots `4..7` at `0x1000_5000..0x1000_8000`, PLIC IRQs
// `5..8`) compatible with upstream Alpine Linux `virtiofs.ko` + `fuse.ko`:
//   - 40-byte device configuration space (`0x100..0x127`):
//       * `[0x00..0x23]`: 36-byte UTF-8 mount tag (zero-padded when < 36 bytes)
//       * `[0x24..0x27]`: little-endian `num_request_queues = 1`
//   - Two split virtqueues (no notification queue since `VIRTIO_FS_F_NOTIFICATION`
//     is not advertised):
//       * Queue `0` (`hiprio`):  `max_size = 128` (`FORGET`, `BATCH_FORGET`, `INTERRUPT`)
//       * Queue `1` (`request`): `max_size = 256` (normal FUSE v7.31 requests)
//   - Delegates all FUSE protocol decoding and sandboxed host filesystem access
//     to an owned `FuseServer` instance, keeping transport & protocol cleanly
//     separated so a future async worker-pool upgrade only touches this adapter.
// =============================================================================

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "devices/virtio_mmio.hpp"
#include "fs/fuse_protocol.hpp"
#include "fs/fuse_server.hpp"

namespace prism {

// VirtIO 1.2 §5.11 filesystem device backend wrapping one sandboxed `FuseServer`.
class VirtioFsBackend final : public VirtioDeviceBackend {
 public:
  static constexpr uint32_t kDeviceIdFs = 26U;
  static constexpr uint32_t kQueueHiprio = 0U;
  static constexpr uint32_t kQueueRequest = 1U;
  static constexpr uint32_t kHiprioQueueMax = 128U;
  static constexpr uint32_t kRequestQueueMax = 256U;

  // VirtIO 1.2 §5.11.4 `struct virtio_fs_config`: `tag[36]` + `num_request_queues`.
  static constexpr size_t kConfigSize = fuse::kMaxTagLength + sizeof(uint32_t);
  static constexpr uint32_t kNumRequestQueues = 1U;

  // Defensive upper bound on a single gathered FUSE request buffer (header +
  // 128 KiB max write payload + generous headroom).
  static constexpr size_t kMaxRequestBytes = 256U * 1024U + 4096U;

  explicit VirtioFsBackend(std::unique_ptr<FuseServer> server);

  const ShareConfig& Config() const noexcept { return server_->Config(); }
  FuseServer& Server() noexcept { return *server_; }
  const FuseServer& Server() const noexcept { return *server_; }

  uint32_t DeviceId() const noexcept override;
  uint64_t DeviceFeatures() const noexcept override;
  std::span<const VirtqueueConfig> QueueConfigs() const noexcept override;
  uint64_t ReadConfig(uint64_t offset, uint8_t size) const override;
  void OnQueueNotify(uint32_t queue_idx, VirtioTransportAccess& transport) override;
  void OnReset() override;

 private:
  uint32_t ProcessChain(const VirtqChain& chain, VirtioTransportAccess& transport);

  std::unique_ptr<FuseServer> server_;
  std::array<uint8_t, kConfigSize> config_bytes_{};

  // Reusable per-device scratch buffers avoiding per-request heap churn.
  std::vector<uint8_t> in_buf_;
  std::vector<uint8_t> out_buf_;
};

}  // namespace prism
