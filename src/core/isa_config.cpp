// =============================================================================
// core/isa_config.cpp — RV64 ISA String Parser, `misa`, & Devicetree Formatting
// =============================================================================

#include "core/isa_config.hpp"

#include <array>
#include <cctype>
#include <string>
#include <string_view>
#include <vector>

namespace prism {
namespace {

// Single source of truth for every recognized RV64 ISA extension, ordered in
// RISC-V canonical ISA string order (single-letter standard extensions first,
// followed by multi-letter `Z*`/`S*` extensions).
struct IsaExtMeta {
  IsaExt ext;
  char single_letter;   // Lowercase single-letter key ('\0' for multi-letter `Z*`/`S*`).
  char misa_letter;     // Uppercase `misa` bit letter ('\0' if not represented in `misa`).
  const char* dt_name;  // Canonical lowercase name for parsing, diagnostics, and FDT.
};

constexpr std::array<IsaExtMeta, 20> kIsaExtTable{{
    {IsaExt::I, 'i', 'I', "i"},
    {IsaExt::M, 'm', 'M', "m"},
    {IsaExt::A, 'a', 'A', "a"},
    {IsaExt::F, 'f', 'F', "f"},
    {IsaExt::D, 'd', 'D', "d"},
    {IsaExt::C, 'c', 'C', "c"},
    {IsaExt::V, 'v', 'V', "v"},
    {IsaExt::ZICSR, '\0', '\0', "zicsr"},
    {IsaExt::ZIFENCEI, '\0', '\0', "zifencei"},
    {IsaExt::ZICNTR, '\0', '\0', "zicntr"},
    {IsaExt::ZBA, '\0', '\0', "zba"},
    {IsaExt::ZBB, '\0', '\0', "zbb"},
    {IsaExt::ZBC, '\0', '\0', "zbc"},
    {IsaExt::ZBS, '\0', '\0', "zbs"},
    {IsaExt::ZICOND, '\0', '\0', "zicond"},
    {IsaExt::ZICBOZ, '\0', '\0', "zicboz"},
    {IsaExt::ZICBOM, '\0', '\0', "zicbom"},
    {IsaExt::SSTC, '\0', '\0', "sstc"},
    {IsaExt::SVNAPOT, '\0', '\0', "svnapot"},
    {IsaExt::SVPBMT, '\0', '\0', "svpbmt"},
}};

std::string ToLowerAscii(std::string_view sv) {
  std::string out;
  out.reserve(sv.size());

  for (const unsigned char ch : sv) {
    out.push_back(static_cast<char>(std::tolower(ch)));
  }

  return out;
}

std::vector<std::string_view> SplitUnderscores(std::string_view sv) {
  std::vector<std::string_view> tokens;
  std::size_t start = 0;

  while (start <= sv.size()) {
    const std::size_t pos = sv.find('_', start);
    if (pos == std::string_view::npos) {
      tokens.push_back(sv.substr(start));
      break;
    }

    tokens.push_back(sv.substr(start, pos - start));
    start = pos + 1;
  }

  return tokens;
}

constexpr uint64_t ExtBit(IsaExt ext) noexcept {
  return uint64_t{1} << static_cast<uint32_t>(ext);
}

constexpr uint64_t MisaLetterBit(char letter) noexcept {
  return uint64_t{1} << static_cast<uint32_t>(letter - 'A');
}

Status EnableSingleLetterExt(IsaConfig& cfg, char letter) {
  if (letter == 'g') {
    // Per the RISC-V Unprivileged Spec, `G` is shorthand for IMAFD + Zicsr + Zifencei.
    cfg.Enable(IsaExt::I);
    cfg.Enable(IsaExt::M);
    cfg.Enable(IsaExt::A);
    cfg.Enable(IsaExt::F);
    cfg.Enable(IsaExt::D);
    cfg.Enable(IsaExt::ZICSR);
    cfg.Enable(IsaExt::ZIFENCEI);
    return Status::Ok();
  }

  if (letter == 'b') {
    // Per the ratified RISC-V B Extension v1.0, single-letter `B` is shorthand
    // for `Zba + Zbb + Zbs` (excluding carry-less multiply `Zbc`).
    cfg.Enable(IsaExt::ZBA);
    cfg.Enable(IsaExt::ZBB);
    cfg.Enable(IsaExt::ZBS);
    return Status::Ok();
  }

  for (const IsaExtMeta& meta : kIsaExtTable) {
    if (meta.single_letter != '\0' && meta.single_letter == letter) {
      cfg.Enable(meta.ext);
      return Status::Ok();
    }
  }

  return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                        "Unsupported single-letter RV64 extension: '{}'", letter);
}

Status EnableMultiLetterExt(IsaConfig& cfg, std::string_view token) {
  for (const IsaExtMeta& meta : kIsaExtTable) {
    if (meta.single_letter == '\0' && token == meta.dt_name) {
      cfg.Enable(meta.ext);
      return Status::Ok();
    }
  }

  return Status::Errorf(ErrorCode::INVALID_ARGUMENT, "Unsupported multi-letter RV64 extension: {}",
                        token);
}

}  // namespace

Result<IsaConfig> IsaConfig::Parse(std::string_view isa_str) {
  const std::string lower = ToLowerAscii(isa_str);
  if (lower.size() <= 4 || lower.compare(0, 4, "rv64") != 0) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                          "ISA string must begin with 'rv64' and include base ISA: {}", isa_str);
  }

  const std::vector<std::string_view> tokens = SplitUnderscores(std::string_view(lower).substr(4));
  if (tokens.empty() || tokens.front().empty()) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                          "ISA string is missing base extension letters: {}", isa_str);
  }

  IsaConfig cfg;

  // Token 0 carries the unseparated single-letter standard extensions (e.g., "imac" or "gc").
  for (const char ch : tokens.front()) {
    const Status st = EnableSingleLetterExt(cfg, ch);
    if (!st.IsOk()) {
      return st;
    }
  }

  if (!cfg.Has(IsaExt::I)) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                          "RV64 ISA string must include base integer ISA 'i' or 'g': {}", isa_str);
  }

  // Subsequent underscore-separated tokens specify multi-letter `Z*`/`S*`
  // extensions (or an underscore-separated single-letter extension such as `_v`).
  for (std::size_t idx = 1; idx < tokens.size(); ++idx) {
    if (tokens[idx].empty()) {
      return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                            "ISA string contains empty extension segment: {}", isa_str);
    }

    const Status st = (tokens[idx].size() == 1) ? EnableSingleLetterExt(cfg, tokens[idx].front())
                                                : EnableMultiLetterExt(cfg, tokens[idx]);
    if (!st.IsOk()) {
      return st;
    }
  }

  // Per RISC-V Unprivileged Spec §12.1, double-precision `D` depends on `F`.
  if (cfg.Has(IsaExt::D) && !cfg.Has(IsaExt::F)) {
    return Status::Errorf(ErrorCode::INVALID_ARGUMENT,
                          "RV64 ISA extension 'd' requires single-precision 'f': {}", isa_str);
  }

  return cfg;
}

bool IsaConfig::Has(IsaExt ext) const noexcept {
  return (ext_mask_ & ExtBit(ext)) != 0;
}

void IsaConfig::Set(IsaExt ext, bool enabled) noexcept {
  const uint64_t bit = ExtBit(ext);
  if (enabled) {
    ext_mask_ |= bit;
  } else {
    ext_mask_ &= ~bit;
  }
}

uint64_t IsaConfig::MisaValue() const noexcept {
  // MXL = 2 in bits [63:62] encodes 64-bit XLEN (RV64) per RISC-V Privileged Spec §3.1.1.
  uint64_t misa = uint64_t{2} << 62;

  for (const IsaExtMeta& meta : kIsaExtTable) {
    if (meta.misa_letter != '\0' && Has(meta.ext)) {
      misa |= MisaLetterBit(meta.misa_letter);
    }
  }

  // Per RISC-V B Extension v1.0, `misa.B` (bit 1) is set iff `Zba`, `Zbb`, and
  // `Zbs` are all enabled.
  if (Has(IsaExt::ZBA) && Has(IsaExt::ZBB) && Has(IsaExt::ZBS)) {
    misa |= MisaLetterBit('B');
  }

  // Supervisor and User privilege modes are represented directly in `misa` bits
  // 'S' (18) and 'U' (20) rather than as instruction-set `IsaExt` entries.
  if (has_supervisor_) {
    misa |= MisaLetterBit('S');
  }
  if (has_user_) {
    misa |= MisaLetterBit('U');
  }

  return misa;
}

std::string IsaConfig::FormatUnimplemented() const {
  const uint64_t missing = UnimplementedMask();
  if (missing == 0ULL) {
    return {};
  }

  std::string out;
  for (const IsaExtMeta& meta : kIsaExtTable) {
    if ((missing & ExtBit(meta.ext)) == 0ULL) {
      continue;
    }
    if (!out.empty()) {
      out += ", ";
    }
    out += meta.dt_name;
  }

  if (out.empty()) {
    return "unknown";
  }

  return out;
}

void IsaConfig::FormatFdtIsa(std::string& isa_str,
                             std::vector<std::string_view>& extensions) const {
  isa_str = "rv64";
  extensions.clear();

  for (const IsaExtMeta& meta : kIsaExtTable) {
    if (!Has(meta.ext)) {
      continue;
    }

    if (meta.single_letter != '\0') {
      isa_str.push_back(meta.single_letter);
    } else {
      isa_str.push_back('_');
      isa_str += meta.dt_name;
    }
    extensions.emplace_back(meta.dt_name);
  }

  // Advertise the ratified `b` composite extension in `riscv,isa-extensions`
  // whenever `Zba`, `Zbb`, and `Zbs` are all present.
  if (Has(IsaExt::ZBA) && Has(IsaExt::ZBB) && Has(IsaExt::ZBS)) {
    extensions.emplace_back("b");
  }
}

}  // namespace prism
