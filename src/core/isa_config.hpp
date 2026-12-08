#pragma once

// =============================================================================
// core/isa_config.hpp — Modular RISC-V ISA Extension Configuration & `misa`
// =============================================================================
//
// Models enabled RISC-V ISA extensions explicitly as a bitmask (`IsaExt`) so
// decoder tables, CSR descriptors, and `misa` generation stay decoupled and
// extensible:
//   - Default profile:
//     `rv64gc_zba_zbb_zbc_zbs_zicond_zicboz_zicbom_zicntr_sstc_svnapot_svpbmt`
//     (`IMAFDC + Zba/Zbb/Zbc/Zbs + Zicond + Zicboz/Zicbom + Zicsr + Zifencei +
//      Zicntr + Sstc + Svnapot + Svpbmt`).
//   - Standard single-letter `B` shorthand expands to `Zba + Zbb + Zbs` and
//     sets `misa.B` (bit 1) whenever all three are enabled.
//   - Reserved future slot: `V`.
//   - Any instruction or CSR belonging to a disabled extension traps cleanly
//     with `IllegalInstruction` rather than relying on scattered ad-hoc checks.
// =============================================================================

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "core/status.hpp"

namespace prism {

// Individual RISC-V ISA extensions gated explicitly by `IsaConfig`.
//
// Implemented extensions: `I`, `M`, `A`, `C`, `F`, `D`, `Zicsr`, `Zifencei`,
// `Zicntr`, `Zba`, `Zbb`, `Zbc`, `Zbs`, `Zicond`, `Zicboz`, `Zicbom`, `Sstc`,
// `Svnapot`, and `Svpbmt`. `V` remains reserved here so decoder tables, CSR
// descriptors, and `misa` generation stay extensible.
enum class IsaExt : uint32_t {
  I = 0,
  M = 1,
  A = 2,
  C = 3,
  ZICSR = 4,
  ZIFENCEI = 5,
  ZICNTR = 6,
  SSTC = 7,
  F = 8,
  D = 9,
  ZBA = 10,
  ZBB = 11,
  ZBC = 12,
  ZBS = 13,
  ZICOND = 14,
  ZICBOZ = 15,
  ZICBOM = 16,
  SVNAPOT = 17,
  SVPBMT = 18,
  V = 19,
};

// Parsed RISC-V ISA configuration controlling instruction decoding, CSR access
// gating, and the read-only `misa` CSR value.
class IsaConfig {
 public:
  IsaConfig() = default;

  // Parses a canonical RV64 ISA string such as:
  //   "rv64imac_zicsr_zifencei_zicntr_sstc"
  // Parsing is case-insensitive and returns `ErrorCode::INVALID_ARGUMENT` if
  // the string lacks an `rv64` base (`I` or `G`) or names an unknown extension.
  static Result<IsaConfig> Parse(std::string_view isa_str);

  bool Has(IsaExt ext) const noexcept;
  void Set(IsaExt ext, bool enabled = true) noexcept;
  void Enable(IsaExt ext) noexcept { Set(ext, true); }
  void Disable(IsaExt ext) noexcept { Set(ext, false); }

  // Computes the RV64 `misa` CSR value:
  // - Bits [63:62]: `MXL = 2` (64-bit XLEN)
  // - Bits [25:0]:  1-bit-per-letter standard extension flags (`A`..`Z`), plus
  //                 `S` (Supervisor) and `U` (User) mode capability bits.
  // Multi-letter `Z*`/`S*` extensions do not occupy bits in `misa`.
  uint64_t MisaValue() const noexcept;

  bool HasSupervisor() const noexcept { return has_supervisor_; }
  bool HasUser() const noexcept { return has_user_; }
  void SetSupervisor(bool enabled) noexcept { has_supervisor_ = enabled; }
  void SetUser(bool enabled) noexcept { has_user_ = enabled; }
  uint64_t ExtensionMask() const noexcept { return ext_mask_; }

  // Architectural instruction-address alignment mask (`IALIGN = 16` with `C`,
  // `32` without `C`): clears bit 0 when `C` is enabled, or bits [1:0] otherwise.
  uint64_t IalignMask() const noexcept { return Has(IsaExt::C) ? ~uint64_t{1} : ~uint64_t{3}; }

  // Bitmask of `IsaExt` values currently implemented end-to-end by the decoder,
  // translators, CSR bank, and runtime. Reserved future extension (`V`) remains
  // parseable by `IsaConfig::Parse` but is excluded here so `Machine` rejects
  // it rather than advertising unsupported hardware to the guest.
  static constexpr uint64_t ImplementedMask() noexcept {
    return (uint64_t{1} << static_cast<uint32_t>(IsaExt::I)) |
           (uint64_t{1} << static_cast<uint32_t>(IsaExt::M)) |
           (uint64_t{1} << static_cast<uint32_t>(IsaExt::A)) |
           (uint64_t{1} << static_cast<uint32_t>(IsaExt::C)) |
           (uint64_t{1} << static_cast<uint32_t>(IsaExt::ZICSR)) |
           (uint64_t{1} << static_cast<uint32_t>(IsaExt::ZIFENCEI)) |
           (uint64_t{1} << static_cast<uint32_t>(IsaExt::ZICNTR)) |
           (uint64_t{1} << static_cast<uint32_t>(IsaExt::SSTC)) |
           (uint64_t{1} << static_cast<uint32_t>(IsaExt::F)) |
           (uint64_t{1} << static_cast<uint32_t>(IsaExt::D)) |
           (uint64_t{1} << static_cast<uint32_t>(IsaExt::ZBA)) |
           (uint64_t{1} << static_cast<uint32_t>(IsaExt::ZBB)) |
           (uint64_t{1} << static_cast<uint32_t>(IsaExt::ZBC)) |
           (uint64_t{1} << static_cast<uint32_t>(IsaExt::ZBS)) |
           (uint64_t{1} << static_cast<uint32_t>(IsaExt::ZICOND)) |
           (uint64_t{1} << static_cast<uint32_t>(IsaExt::ZICBOZ)) |
           (uint64_t{1} << static_cast<uint32_t>(IsaExt::ZICBOM)) |
           (uint64_t{1} << static_cast<uint32_t>(IsaExt::SVNAPOT)) |
           (uint64_t{1} << static_cast<uint32_t>(IsaExt::SVPBMT));
  }

  // Returns the bitmask of enabled extensions that are not yet implemented.
  uint64_t UnimplementedMask() const noexcept { return ext_mask_ & ~ImplementedMask(); }

  // Formats enabled but unimplemented extensions as a comma-separated list
  // (e.g. `"zbb, v"`), or an empty string if all enabled extensions are supported.
  std::string FormatUnimplemented() const;

  // Formats canonical Devicetree `riscv,isa` (e.g.
  // `"rv64imafdc_zicsr_zifencei_zicntr_sstc"`) and the ordered
  // `riscv,isa-extensions` string list directly from `IsaConfig`'s extension
  // metadata table so DTB generation never drifts from ISA parsing.
  void FormatFdtIsa(std::string& isa_str, std::vector<std::string_view>& extensions) const;

 private:
  uint64_t ext_mask_ = 0;
  bool has_supervisor_ = true;
  bool has_user_ = true;
};

}  // namespace prism
