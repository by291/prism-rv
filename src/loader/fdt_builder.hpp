#pragma once

// =============================================================================
// loader/fdt_builder.hpp — Zero-Dependency Flattened Device Tree (DTB v17)
// =============================================================================
//
// Implements a streaming, big-endian Devicetree Blob (FDT v17) writer and a
// QEMU `virt`-compatible RISC-V platform DTB generator (`BuildVirtFdt`):
//   - `FdtBuilder` encodes the 40-byte `fdt_header` (`0xD00DFEED`, version 17,
//     last_comp_version 16), 8-byte-aligned empty `mem_rsvmap` terminator,
//     4-byte-aligned structure block tokens (`FDT_BEGIN_NODE`, `FDT_END_NODE`,
//     `FDT_PROP`, `FDT_END`), and deduplicated strings block.
//   - `BuildVirtFdt` synthesizes the complete QEMU `virt` device tree consumed
//     by OpenSBI (`fw_dynamic.bin` / `fw_jump.bin`) and upstream Linux:
//       * `/` root, `/poweroff` (`syscon-poweroff`), `/reboot` (`syscon-reboot`)
//       * `/memory@<dram_base>`
//       * `/cpus` (`cpu@0..N-1` with `riscv,sv39`, `riscv,isa`,
//         `riscv,isa-extensions`, `riscv,cpu-intc`, and `cpu-map`)
//       * `/aliases` (`serial0`), `/chosen` (`stdout-path`, `bootargs`,
//         optional `linux,initrd-start`/`linux,initrd-end`, 32-byte `rng-seed`)
//       * `/soc` (`clint@2000000`, `interrupt-controller@c000000`,
//         `serial@10000000`, `test@100000`, optional `virtio_mmio@10001000`).
//
// ARCHITECTURAL INVARIANTS:
// 1. Zero external C library dependencies (`libfdt` not required) and zero C++
//    exceptions: structural misuse (unclosed or over-closed nodes) surfaces as
//    `Status::Error(ErrorCode::INVALID_ARGUMENT, ...)` from `Finish()`.
// 2. All integer tokens and cell arrays are serialized in big-endian byte order
//    per Devicetree Specification v0.4 §5.
// =============================================================================

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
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

  FdtBuilder() = default;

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
  void AppendBe32(std::vector<uint8_t>& out, uint32_t value) const;
  void AppendBe64(std::vector<uint8_t>& out, uint64_t value) const;
  void PadTo4Bytes(std::vector<uint8_t>& out) const;
  uint32_t InternString(std::string_view name);

  std::vector<uint8_t> structs_;
  std::vector<char> strings_;
  std::unordered_map<std::string, uint32_t> string_offsets_;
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
