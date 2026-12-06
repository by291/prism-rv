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

// QEMU `virt` platform constants matching `prism-rv`'s MMIO map and IRQs.
constexpr uint32_t kMaxVirtHarts = 8U;
constexpr uint32_t kTimebaseHz = 10'000'000U;  // 10 MHz CLINT timebase.
constexpr uint32_t kUartClockHz = 3'686'400U;  // Standard QEMU `virt` NS16550A clock.
constexpr uint64_t kSifiveTestBase = 0x0010'0000ULL;
constexpr uint64_t kSifiveTestSize = 0x1000ULL;
constexpr uint32_t kSifiveFinisherPass = 0x5555U;
constexpr uint32_t kSifiveFinisherReset = 0x7777U;
constexpr uint64_t kClintBase = 0x0200'0000ULL;
constexpr uint64_t kClintSize = 0x10000ULL;
constexpr uint64_t kPlicBase = 0x0C00'0000ULL;
constexpr uint64_t kPlicDtbSize = 0x0060'0000ULL;  // 6 MiB covers priority/enable/16 contexts.
constexpr uint32_t kPlicNdev = 95U;
constexpr uint64_t kUartBase = 0x1000'0000ULL;
constexpr uint64_t kUartSize = 0x100ULL;
constexpr uint32_t kUartIrq = 10U;
constexpr uint64_t kVirtioBlkBase = 0x1000'1000ULL;
constexpr uint64_t kVirtioBlkSize = 0x1000ULL;
constexpr uint32_t kVirtioBlkIrq = 1U;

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

// Builds canonical `riscv,isa` string and `riscv,isa-extensions` list from `IsaConfig`.
void BuildIsaProperties(const IsaConfig& isa, std::string& isa_str,
                        std::vector<std::string_view>& extensions) {
  isa_str = "rv64";
  extensions.clear();

  struct ExtMapping {
    IsaExt ext;
    const char* single_letter;  // Non-null for single-letter base extensions.
    const char* dt_name;        // Lowercase extension name for `riscv,isa-extensions`.
  };

  static constexpr std::array<ExtMapping, 12> kMappings{{
      {IsaExt::I, "i", "i"},
      {IsaExt::M, "m", "m"},
      {IsaExt::A, "a", "a"},
      {IsaExt::F, "f", "f"},
      {IsaExt::D, "d", "d"},
      {IsaExt::C, "c", "c"},
      {IsaExt::V, "v", "v"},
      {IsaExt::ZICSR, nullptr, "zicsr"},
      {IsaExt::ZIFENCEI, nullptr, "zifencei"},
      {IsaExt::ZICNTR, nullptr, "zicntr"},
      {IsaExt::ZBB, nullptr, "zbb"},
      {IsaExt::SSTC, nullptr, "sstc"},
  }};

  for (const ExtMapping& m : kMappings) {
    if (!isa.Has(m.ext)) {
      continue;
    }
    if (m.single_letter != nullptr) {
      isa_str += m.single_letter;
    } else {
      isa_str += '_';
      isa_str += m.dt_name;
    }
    extensions.emplace_back(m.dt_name);
  }
}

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
  if (cfg.num_harts == 0U || cfg.num_harts > kMaxVirtHarts) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                          "BuildVirtFdt: num_harts must be in 1..{} (got {})", kMaxVirtHarts,
                          cfg.num_harts);
  }
  if (cfg.dram_size == 0ULL) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT, "BuildVirtFdt: dram_size must be non-zero");
  }
  if (cfg.initrd_range.has_value() && cfg.initrd_range->first > cfg.initrd_range->second) {
    return Status::Error(ErrorCode::INVALID_ARGUMENT,
                         "BuildVirtFdt: initrd_range start exceeds end");
  }

  std::string isa_str;
  std::vector<std::string_view> isa_extensions;
  BuildIsaProperties(cfg.isa, isa_str, isa_extensions);

  FdtBuilder fdt;
  fdt.BeginNode("");
  fdt.PropU32("#address-cells", 2U);
  fdt.PropU32("#size-cells", 2U);
  fdt.PropString("compatible", "riscv-virtio");
  fdt.PropString("model", "riscv-virtio,qemu");

  // `syscon-poweroff` and `syscon-reboot` wired to `/soc/test@100000`.
  fdt.BeginNode("poweroff");
  fdt.PropString("compatible", "syscon-poweroff");
  fdt.PropU32("regmap", kTestPhandle);
  fdt.PropU32("offset", 0U);
  fdt.PropU32("value", kSifiveFinisherPass);
  fdt.EndNode();

  fdt.BeginNode("reboot");
  fdt.PropString("compatible", "syscon-reboot");
  fdt.PropU32("regmap", kTestPhandle);
  fdt.PropU32("offset", 0U);
  fdt.PropU32("value", kSifiveFinisherReset);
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
  fdt.PropU32("timebase-frequency", kTimebaseHz);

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
  fdt.PropString("serial0", "/soc/serial@10000000");
  fdt.EndNode();

  fdt.BeginNode("chosen");
  fdt.PropString("stdout-path", "/soc/serial@10000000");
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

  // CLINT (`0x0200_0000`): M-mode software (3) and timer (7) interrupts per hart.
  {
    fdt.BeginNode("clint@2000000");
    const std::array<std::string_view, 2> compat{"sifive,clint0", "riscv,clint0"};
    fdt.PropStringList("compatible", compat);
    const std::array<uint64_t, 2> reg{kClintBase, kClintSize};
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

  // PLIC (`0x0C00_0000`): M-mode (11) and S-mode (9) external interrupts per hart.
  {
    fdt.BeginNode("interrupt-controller@c000000");
    fdt.PropU32("phandle", kPlicPhandle);
    fdt.PropU32("#address-cells", 0U);
    fdt.PropU32("#interrupt-cells", 1U);
    fdt.PropEmpty("interrupt-controller");
    const std::array<std::string_view, 2> compat{"sifive,plic-1.0.0", "riscv,plic0"};
    fdt.PropStringList("compatible", compat);
    fdt.PropU32("riscv,ndev", kPlicNdev);
    const std::array<uint64_t, 2> reg{kPlicBase, kPlicDtbSize};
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

  // NS16550A UART0 (`0x1000_0000`, PLIC IRQ 10).
  {
    fdt.BeginNode("serial@10000000");
    fdt.PropString("compatible", "ns16550a");
    const std::array<uint64_t, 2> reg{kUartBase, kUartSize};
    fdt.PropU64Array("reg", reg);
    fdt.PropU32("clock-frequency", kUartClockHz);
    fdt.PropU32("interrupt-parent", kPlicPhandle);
    fdt.PropU32("interrupts", kUartIrq);
    fdt.EndNode();
  }

  // SiFive Test Finisher / syscon (`0x0010_0000`) for OpenSBI SRST & Linux poweroff.
  {
    fdt.BeginNode("test@100000");
    fdt.PropU32("phandle", kTestPhandle);
    const std::array<std::string_view, 3> compat{"sifive,test1", "sifive,test0", "syscon"};
    fdt.PropStringList("compatible", compat);
    const std::array<uint64_t, 2> reg{kSifiveTestBase, kSifiveTestSize};
    fdt.PropU64Array("reg", reg);
    fdt.EndNode();
  }

  // VirtIO-MMIO v2 block device (`0x1000_1000`, PLIC IRQ 1) when disk is attached.
  if (cfg.has_virtio_blk) {
    fdt.BeginNode("virtio_mmio@10001000");
    fdt.PropString("compatible", "virtio,mmio");
    const std::array<uint64_t, 2> reg{kVirtioBlkBase, kVirtioBlkSize};
    fdt.PropU64Array("reg", reg);
    fdt.PropU32("interrupt-parent", kPlicPhandle);
    fdt.PropU32("interrupts", kVirtioBlkIrq);
    fdt.EndNode();
  }

  fdt.EndNode();  // `/soc`
  fdt.EndNode();  // `/`
  return fdt.Finish();
}

}  // namespace prism
