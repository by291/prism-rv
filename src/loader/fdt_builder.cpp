// =============================================================================
// loader/fdt_builder.cpp — Zero-Dependency Flattened Device Tree (DTB v17)
// =============================================================================

#include "loader/fdt_builder.hpp"

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <string_view>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/random.h>
#include <unistd.h>
#include <cerrno>
#endif

#include <fmt/format.h>

#include "devices/virt_map.hpp"

namespace prism {
namespace {

// Devicetree Specification v0.4 §5.4 structure block tokens.
constexpr uint32_t kFdtBeginNode = 1U;
constexpr uint32_t kFdtEndNode = 2U;
constexpr uint32_t kFdtProp = 3U;
constexpr uint32_t kFdtEnd = 9U;

// Fixed DTB header (40 bytes) + 16-byte empty `mem_rsvmap` terminator.
constexpr uint32_t kFdtHeaderSize = 40U;
constexpr uint32_t kFdtRsvMapSize = 16U;

// RISC-V local interrupt cause codes referenced by `interrupts-extended`.
constexpr uint32_t kIrqMSoft = 3U;
constexpr uint32_t kIrqMTimer = 7U;
constexpr uint32_t kIrqSExt = 9U;
constexpr uint32_t kIrqMExt = 11U;

// Deterministic phandle assignments across QEMU `virt` nodes.
constexpr uint32_t CpuPhandle(uint32_t hart_id) noexcept {
  return 1U + (hart_id * 2U);
}
constexpr uint32_t IntcPhandle(uint32_t hart_id) noexcept {
  return 2U + (hart_id * 2U);
}
constexpr uint32_t kPlicPhandle = 100U;
constexpr uint32_t kTestPhandle = 101U;

void FillRngSeed(std::array<uint8_t, 32>& seed) noexcept {
#if defined(__APPLE__) || defined(__FreeBSD__) || defined(__OpenBSD__)
  ::arc4random_buf(seed.data(), seed.size());
#else
  size_t filled = 0U;
#if defined(__linux__)
  // Prefer Linux `getrandom(2)` (exception-free, no fd exhaustion) and fall
  // back to `/dev/urandom` if unavailable in minimal container environments.
  while (filled < seed.size()) {
    const ssize_t n = ::getrandom(seed.data() + filled, seed.size() - filled, 0);
    if (n > 0) {
      filled += static_cast<size_t>(n);
      continue;
    }
    if (n < 0 && errno == EINTR) {
      continue;
    }
    break;
  }

  if (filled < seed.size()) {
    const int fd = ::open("/dev/urandom", O_RDONLY | O_CLOEXEC);
    if (fd >= 0) {
      while (filled < seed.size()) {
        const ssize_t n = ::read(fd, seed.data() + filled, seed.size() - filled);
        if (n > 0) {
          filled += static_cast<size_t>(n);
          continue;
        }
        if (n < 0 && errno == EINTR) {
          continue;
        }
        break;
      }
      ::close(fd);
    }
  }
#endif

  if (filled < seed.size()) {
    // Non-constant clock-mixed fallback if OS entropy is unavailable.
    const uint64_t ticks =
        static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
    uint64_t state = 0x9E3779B97F4A7C15ULL ^ ticks;
    if (state == 0ULL) {
      // Avoid the xorshift64* zero fixed point.
      state = 0x9E3779B97F4A7C15ULL;
    }
    for (size_t i = filled; i < seed.size(); ++i) {
      state ^= state >> 12;
      state ^= state << 25;
      state ^= state >> 27;
      seed[i] = static_cast<uint8_t>((state * 0x2545F4914F6CDD1DULL) >> 56);
    }
  }
#endif
}

}  // namespace

void FdtBuilder::AppendBe32(std::vector<uint8_t>& out, uint32_t value) const {
  out.push_back(static_cast<uint8_t>((value >> 24) & 0xFFU));
  out.push_back(static_cast<uint8_t>((value >> 16) & 0xFFU));
  out.push_back(static_cast<uint8_t>((value >> 8) & 0xFFU));
  out.push_back(static_cast<uint8_t>(value & 0xFFU));
}

void FdtBuilder::AppendBe64(std::vector<uint8_t>& out, uint64_t value) const {
  AppendBe32(out, static_cast<uint32_t>(value >> 32));
  AppendBe32(out, static_cast<uint32_t>(value & 0xFFFF'FFFFULL));
}

void FdtBuilder::PadTo4Bytes(std::vector<uint8_t>& out) const {
  while ((out.size() & 3U) != 0U) {
    out.push_back(0U);
  }
}

uint32_t FdtBuilder::InternString(std::string_view name) {
  const std::string key(name);
  if (const auto it = string_offsets_.find(key); it != string_offsets_.end()) {
    return it->second;
  }

  const uint32_t offset = static_cast<uint32_t>(strings_.size());
  strings_.insert(strings_.end(), name.begin(), name.end());
  strings_.push_back('\0');
  string_offsets_.emplace(key, offset);
  return offset;
}

void FdtBuilder::BeginNode(std::string_view name) {
  if (depth_ == 0) {
    if (saw_root_) {
      invalid_ = true;
      return;
    }
    saw_root_ = true;
  }

  AppendBe32(structs_, kFdtBeginNode);
  structs_.insert(structs_.end(), name.begin(), name.end());
  structs_.push_back('\0');
  PadTo4Bytes(structs_);
  ++depth_;
}

void FdtBuilder::EndNode() {
  if (depth_ <= 0) {
    invalid_ = true;
    return;
  }

  AppendBe32(structs_, kFdtEndNode);
  --depth_;
}

void FdtBuilder::PropEmpty(std::string_view name) {
  PropBytes(name, {});
}

void FdtBuilder::PropU32(std::string_view name, uint32_t value) {
  const std::array<uint32_t, 1> arr{value};
  PropU32Array(name, arr);
}

void FdtBuilder::PropU64(std::string_view name, uint64_t value) {
  const std::array<uint64_t, 1> arr{value};
  PropU64Array(name, arr);
}

void FdtBuilder::PropU32Array(std::string_view name, std::span<const uint32_t> values) {
  std::vector<uint8_t> bytes;
  bytes.reserve(values.size() * sizeof(uint32_t));
  for (uint32_t v : values) {
    AppendBe32(bytes, v);
  }
  PropBytes(name, bytes);
}

void FdtBuilder::PropU64Array(std::string_view name, std::span<const uint64_t> values) {
  std::vector<uint8_t> bytes;
  bytes.reserve(values.size() * sizeof(uint64_t));
  for (uint64_t v : values) {
    AppendBe64(bytes, v);
  }
  PropBytes(name, bytes);
}

void FdtBuilder::PropString(std::string_view name, std::string_view value) {
  const std::array<std::string_view, 1> list{value};
  PropStringList(name, list);
}

void FdtBuilder::PropStringList(std::string_view name, std::span<const std::string_view> values) {
  std::vector<uint8_t> bytes;
  for (std::string_view s : values) {
    bytes.insert(bytes.end(), s.begin(), s.end());
    bytes.push_back('\0');
  }
  PropBytes(name, bytes);
}

void FdtBuilder::PropBytes(std::string_view name, std::span<const uint8_t> bytes) {
  if (depth_ <= 0) {
    invalid_ = true;
    return;
  }

  const uint32_t name_off = InternString(name);
  AppendBe32(structs_, kFdtProp);
  AppendBe32(structs_, static_cast<uint32_t>(bytes.size()));
  AppendBe32(structs_, name_off);
  structs_.insert(structs_.end(), bytes.begin(), bytes.end());
  PadTo4Bytes(structs_);
}

Result<std::vector<uint8_t>> FdtBuilder::Finish() const {
  if (invalid_ || !saw_root_ || depth_ != 0) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "FdtBuilder: unbalanced or empty Devicetree structure");
  }

  const uint32_t struct_size = static_cast<uint32_t>(structs_.size() + sizeof(uint32_t));
  const uint32_t strings_size = static_cast<uint32_t>(strings_.size());
  const uint32_t off_mem_rsvmap = kFdtHeaderSize;
  const uint32_t off_dt_struct = off_mem_rsvmap + kFdtRsvMapSize;
  const uint32_t off_dt_strings = off_dt_struct + struct_size;
  const uint32_t total_size = off_dt_strings + strings_size;

  std::vector<uint8_t> dtb;
  dtb.reserve(total_size);

  // 40-byte big-endian `struct fdt_header` (Devicetree Spec §5.2).
  AppendBe32(dtb, kFdtMagic);
  AppendBe32(dtb, total_size);
  AppendBe32(dtb, off_dt_struct);
  AppendBe32(dtb, off_dt_strings);
  AppendBe32(dtb, off_mem_rsvmap);
  AppendBe32(dtb, kFdtVersion);
  AppendBe32(dtb, kFdtLastCompVersion);
  AppendBe32(dtb, 0U);  // `boot_cpuid_phys = 0`
  AppendBe32(dtb, strings_size);
  AppendBe32(dtb, struct_size);

  // Empty 16-byte `mem_rsvmap` terminator (`address = 0, size = 0`).
  AppendBe64(dtb, 0ULL);
  AppendBe64(dtb, 0ULL);

  // Structure block followed by `FDT_END`.
  dtb.insert(dtb.end(), structs_.begin(), structs_.end());
  AppendBe32(dtb, kFdtEnd);

  // Deduplicated strings block.
  dtb.insert(dtb.end(), strings_.begin(), strings_.end());
  return dtb;
}

Result<std::vector<uint8_t>> BuildVirtFdt(const VirtFdtConfig& cfg) {
  if (cfg.num_harts == 0U || cfg.num_harts > virt_map::kMaxHarts) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                          "BuildVirtFdt: num_harts must be in 1..{} (got {})", virt_map::kMaxHarts,
                          cfg.num_harts);
  }
  if (cfg.dram_size == 0ULL) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT, "BuildVirtFdt: dram_size must be non-zero");
  }
  if (cfg.initrd_range.has_value() && cfg.initrd_range->first > cfg.initrd_range->second) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "BuildVirtFdt: initrd_range start exceeds end");
  }

  // Validate active VirtIO-MMIO slot descriptors up front so malformed or
  // colliding apertures fail cleanly instead of emitting broken Devicetrees.
  for (size_t i = 0U; i < cfg.virtio_mmio_slots.size(); ++i) {
    const virt_map::VirtioMmioSlotDesc& slot = cfg.virtio_mmio_slots[i];
    if (slot.size == 0ULL || slot.irq == 0U || slot.irq > virt_map::kPlicNumSources) {
      return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                            "BuildVirtFdt: invalid VirtIO-MMIO slot {} (base=0x{:x}, size=0x{:x}, "
                            "irq={})",
                            slot.slot, slot.base, slot.size, slot.irq);
    }

    for (size_t j = 0U; j < i; ++j) {
      const virt_map::VirtioMmioSlotDesc& prev = cfg.virtio_mmio_slots[j];
      if (prev.base == slot.base || prev.irq == slot.irq) {
        return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                              "BuildVirtFdt: duplicate VirtIO-MMIO base/IRQ across slots {} and {}",
                              prev.slot, slot.slot);
      }
    }
  }

  std::string isa_str;
  std::vector<std::string_view> isa_extensions;
  cfg.isa.FormatFdtIsa(isa_str, isa_extensions);

  const std::string uart_node = fmt::format("serial@{:x}", virt_map::kUartBase);
  const std::string uart_path = fmt::format("/soc/{}", uart_node);

  FdtBuilder fdt;
  fdt.BeginNode("");
  fdt.PropU32("#address-cells", 2U);
  fdt.PropU32("#size-cells", 2U);
  fdt.PropString("compatible", "riscv-virtio");
  fdt.PropString("model", "riscv-virtio,qemu");

  // `syscon-poweroff` and `syscon-reboot` wired to `/soc/test@<base>`.
  fdt.BeginNode("poweroff");
  fdt.PropString("compatible", "syscon-poweroff");
  fdt.PropU32("regmap", kTestPhandle);
  fdt.PropU32("offset", 0U);
  fdt.PropU32("value", virt_map::kSifiveFinisherPass);
  fdt.EndNode();

  fdt.BeginNode("reboot");
  fdt.PropString("compatible", "syscon-reboot");
  fdt.PropU32("regmap", kTestPhandle);
  fdt.PropU32("offset", 0U);
  fdt.PropU32("value", virt_map::kSifiveFinisherReset);
  fdt.EndNode();

  // Main DRAM region (`/memory@<dram_base>`).
  fdt.BeginNode(fmt::format("memory@{:x}", cfg.dram_base));
  fdt.PropString("device_type", "memory");
  const std::array<uint64_t, 2> mem_reg{cfg.dram_base, cfg.dram_size};
  fdt.PropU64Array("reg", mem_reg);
  fdt.EndNode();

  // CPU topology (`/cpus/cpu@0..N-1` + `cpu-map`).
  fdt.BeginNode("cpus");
  fdt.PropU32("#address-cells", 1U);
  fdt.PropU32("#size-cells", 0U);
  fdt.PropU32("timebase-frequency", virt_map::kTimebaseHz);

  for (uint32_t h = 0; h < cfg.num_harts; ++h) {
    fdt.BeginNode(fmt::format("cpu@{}", h));
    fdt.PropU32("phandle", CpuPhandle(h));
    fdt.PropString("device_type", "cpu");
    fdt.PropU32("reg", h);
    fdt.PropString("status", "okay");
    fdt.PropString("compatible", "riscv");
    fdt.PropString("mmu-type", "riscv,sv39");
    fdt.PropString("riscv,isa-base", "rv64i");
    fdt.PropString("riscv,isa", isa_str);
    if (!isa_extensions.empty()) {
      fdt.PropStringList("riscv,isa-extensions", isa_extensions);
    }

    fdt.BeginNode("interrupt-controller");
    fdt.PropU32("#interrupt-cells", 1U);
    fdt.PropEmpty("interrupt-controller");
    fdt.PropString("compatible", "riscv,cpu-intc");
    fdt.PropU32("phandle", IntcPhandle(h));
    fdt.EndNode();

    fdt.EndNode();
  }

  fdt.BeginNode("cpu-map");
  fdt.BeginNode("cluster0");
  for (uint32_t h = 0; h < cfg.num_harts; ++h) {
    fdt.BeginNode(fmt::format("core{}", h));
    fdt.PropU32("cpu", CpuPhandle(h));
    fdt.EndNode();
  }
  fdt.EndNode();
  fdt.EndNode();

  fdt.EndNode();  // `/cpus`

  // Console alias and `/chosen` boot parameters.
  fdt.BeginNode("aliases");
  fdt.PropString("serial0", uart_path);
  fdt.EndNode();

  fdt.BeginNode("chosen");
  fdt.PropString("stdout-path", uart_path);
  if (!cfg.bootargs.empty()) {
    fdt.PropString("bootargs", cfg.bootargs);
  }
  if (cfg.initrd_range.has_value()) {
    fdt.PropU64("linux,initrd-start", cfg.initrd_range->first);
    fdt.PropU64("linux,initrd-end", cfg.initrd_range->second);
  }
  std::array<uint8_t, 32> rng_seed{};
  FillRngSeed(rng_seed);
  fdt.PropBytes("rng-seed", rng_seed);
  fdt.EndNode();

  // `/soc` MMIO bus housing CLINT, PLIC, NS16550A UART, SiFive Test, and VirtIO-blk.
  fdt.BeginNode("soc");
  fdt.PropU32("#address-cells", 2U);
  fdt.PropU32("#size-cells", 2U);
  fdt.PropString("compatible", "simple-bus");
  fdt.PropEmpty("ranges");

  // CLINT: M-mode software (3) and timer (7) interrupts per hart.
  {
    fdt.BeginNode(fmt::format("clint@{:x}", virt_map::kClintBase));
    const std::array<std::string_view, 2> compat{"sifive,clint0", "riscv,clint0"};
    fdt.PropStringList("compatible", compat);
    const std::array<uint64_t, 2> reg{virt_map::kClintBase, virt_map::kClintSize};
    fdt.PropU64Array("reg", reg);

    std::vector<uint32_t> irqs;
    irqs.reserve(static_cast<size_t>(cfg.num_harts) * 4U);
    for (uint32_t h = 0; h < cfg.num_harts; ++h) {
      irqs.push_back(IntcPhandle(h));
      irqs.push_back(kIrqMSoft);
      irqs.push_back(IntcPhandle(h));
      irqs.push_back(kIrqMTimer);
    }
    fdt.PropU32Array("interrupts-extended", irqs);
    fdt.EndNode();
  }

  // PLIC: M-mode (11) and S-mode (9) external interrupts per hart.
  {
    fdt.BeginNode(fmt::format("interrupt-controller@{:x}", virt_map::kPlicBase));
    fdt.PropU32("phandle", kPlicPhandle);
    fdt.PropU32("#address-cells", 0U);
    fdt.PropU32("#interrupt-cells", 1U);
    fdt.PropEmpty("interrupt-controller");
    const std::array<std::string_view, 2> compat{"sifive,plic-1.0.0", "riscv,plic0"};
    fdt.PropStringList("compatible", compat);
    fdt.PropU32("riscv,ndev", virt_map::kPlicNumSources);
    const std::array<uint64_t, 2> reg{virt_map::kPlicBase, virt_map::kPlicSize};
    fdt.PropU64Array("reg", reg);

    std::vector<uint32_t> irqs;
    irqs.reserve(static_cast<size_t>(cfg.num_harts) * 4U);
    for (uint32_t h = 0; h < cfg.num_harts; ++h) {
      irqs.push_back(IntcPhandle(h));
      irqs.push_back(kIrqMExt);
      irqs.push_back(IntcPhandle(h));
      irqs.push_back(kIrqSExt);
    }
    fdt.PropU32Array("interrupts-extended", irqs);
    fdt.EndNode();
  }

  // NS16550A UART0.
  {
    fdt.BeginNode(uart_node);
    fdt.PropString("compatible", "ns16550a");
    const std::array<uint64_t, 2> reg{virt_map::kUartBase, virt_map::kUartSize};
    fdt.PropU64Array("reg", reg);
    fdt.PropU32("clock-frequency", virt_map::kUartClockHz);
    fdt.PropU32("interrupt-parent", kPlicPhandle);
    fdt.PropU32("interrupts", virt_map::kUartIrq);
    fdt.EndNode();
  }

  // SiFive Test Finisher / syscon for OpenSBI SRST & Linux poweroff.
  {
    fdt.BeginNode(fmt::format("test@{:x}", virt_map::kSifiveTestBase));
    fdt.PropU32("phandle", kTestPhandle);
    const std::array<std::string_view, 3> compat{"sifive,test1", "sifive,test0", "syscon"};
    fdt.PropStringList("compatible", compat);
    const std::array<uint64_t, 2> reg{virt_map::kSifiveTestBase, virt_map::kSifiveTestSize};
    fdt.PropU64Array("reg", reg);
    fdt.EndNode();
  }

  // Active VirtIO-MMIO v2 device slots emitted from the board's single-source topology.
  for (const virt_map::VirtioMmioSlotDesc& slot : cfg.virtio_mmio_slots) {
    fdt.BeginNode(fmt::format("virtio_mmio@{:x}", slot.base));
    fdt.PropString("compatible", "virtio,mmio");
    const std::array<uint64_t, 2> reg{slot.base, slot.size};
    fdt.PropU64Array("reg", reg);
    fdt.PropU32("interrupt-parent", kPlicPhandle);
    fdt.PropU32("interrupts", slot.irq);
    fdt.EndNode();
  }

  fdt.EndNode();  // `/soc`
  fdt.EndNode();  // `/`
  return fdt.Finish();
}

}  // namespace prism
