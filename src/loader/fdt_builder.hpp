#pragma once

// =============================================================================
// loader/fdt_builder.hpp — `libfdt`-Backed Flattened Device Tree (DTB v17)
// =============================================================================
//
// Implements a streaming, big-endian Devicetree Blob (FDT v17) writer backed by
// `libfdt`'s Sequential Write API (`fdt_create`, `fdt_resize`, `fdt_finish`,
// `fdt_check_full`) and a QEMU `virt`-compatible RISC-V platform DTB generator
// (`BuildVirtFdt`):
//   - `FdtBuilder` delegates binary header, 16-byte-aligned `mem_rsvmap`,
//     4-byte-aligned structure block tokens (`FDT_BEGIN_NODE`, `FDT_END_NODE`,
//     `FDT_PROP`, `FDT_END`), and deduplicated strings block encoding to
//     `libfdt`, while growing its internal staging buffer dynamically (2x up to
//     `kMaxBufferBytes`) whenever `-FDT_ERR_NOSPACE` is reported.
//   - `BuildVirtFdt` synthesizes the complete QEMU `virt` device tree consumed
//     by OpenSBI (`fw_dynamic.bin` / `fw_jump.bin`) and upstream Linux:
//       * `/` root, `/poweroff` (`syscon-poweroff`), `/reboot` (`syscon-reboot`)
//       * `/memory@<dram_base>`
//       * `/cpus` (`cpu@0..N-1` with `riscv,sv57`, `riscv,isa`,
//         `riscv,isa-extensions`, `riscv,cpu-intc`, and `cpu-map`)
//       * `/aliases` (`serial0`), `/chosen` (`stdout-path`, `bootargs`,
//         optional `linux,initrd-start`/`linux,initrd-end`, 32-byte `rng-seed`)
//       * `/soc` (`clint@2000000`, `interrupt-controller@c000000`,
//         `serial@10000000`, `test@100000`, `rtc@101000`, optional
//         `virtio_mmio@10001000..`).
//
// ARCHITECTURAL INVARIANTS:
// 1. `<libfdt.h>` stays strictly private inside `fdt_builder.cpp`; callers only
//    see the C++20 `FdtBuilder` interface and `Result<std::vector<uint8_t>>`.
// 2. Structural validation (`depth_`, `saw_root_`, `invalid_`) is enforced in
//    addition to `libfdt` because `libfdt`'s sequential-write API does not
//    track node nesting depth, underflow, or duplicate root nodes.
// 3. `Finish() const` operates on a copy of the staging buffer so repeated
//    calls remain non-mutating and idempotent, and validates every emitted DTB
//    with `fdt_check_full`.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "core/isa_config.hpp"
#include "core/status.hpp"
#include "devices/virt_map.hpp"

namespace prism {

// Low-level streaming Flattened Device Tree (DTB v17) binary encoder.
class FdtBuilder {
 public:
  static constexpr uint32_t kFdtMagic = 0xD00DFEEdu;
  static constexpr uint32_t kFdtVersion = 17U;
  static constexpr uint32_t kFdtLastCompVersion = 16U;

  // Initializes a sequential-write `libfdt` staging buffer with an empty
  // memory reservation map ready for the root node (`BeginNode("")`).
  FdtBuilder();

  // Opens a child node (pass `""` for the mandatory root node).
  void BeginNode(std::string_view name);

  // Closes the current node. Closing past depth 0 marks the builder invalid.
  void EndNode();

  // Appends properties to the currently open node.
  void PropEmpty(std::string_view name);
  void PropU32(std::string_view name, uint32_t value);
  void PropU64(std::string_view name, uint64_t value);
  void PropU32Array(std::string_view name, std::span<const uint32_t> values);
  void PropU64Array(std::string_view name, std::span<const uint64_t> values);
  void PropString(std::string_view name, std::string_view value);
  void PropStringList(std::string_view name, std::span<const std::string_view> values);
  void PropBytes(std::string_view name, std::span<const uint8_t> bytes);

  // Finalizes and returns the complete DTB v17 binary image.
  Result<std::vector<uint8_t>> Finish() const;

 private:
  static constexpr size_t kInitialBufferBytes = 4096U;
  static constexpr size_t kMaxBufferBytes = 16U * 1024U * 1024U;

  // Encodes a single property into the currently open node with UBSan-safe
  // empty-payload handling and automatic 2x buffer growth.
  void AppendProperty(std::string_view name, const void* data, size_t len);

  std::vector<uint8_t> buf_;
  int depth_ = 0;
  bool saw_root_ = false;
  bool invalid_ = false;
};

// Platform topology parameters used to synthesize a QEMU `virt`-compatible DTB.
struct VirtFdtConfig {
  uint64_t dram_base = 0x8000'0000ULL;
  uint64_t dram_size = 256ULL * 1024ULL * 1024ULL;
  uint32_t num_harts = 1U;
  IsaConfig isa;
  std::string bootargs;
  std::optional<std::pair<uint64_t, uint64_t>> initrd_range;  // `[start, end)` physical range.
  std::vector<virt_map::VirtioMmioSlotDesc> virtio_mmio_slots;
};

// Generates a complete QEMU `virt`-compatible RISC-V DTB v17 binary image.
Result<std::vector<uint8_t>> BuildVirtFdt(const VirtFdtConfig& cfg);

}  // namespace prism
