// =============================================================================
// debug/gdb_target_xml.cpp — Static-CSR-Driven GDB Target XML Description
// =============================================================================

#include "debug/gdb_target_xml.hpp"

#include <array>
#include <cstdint>
#include <utility>

#include <fmt/format.h>

#include "core/csr.hpp"

namespace prism {

std::vector<GdbCsrEntry> BuildDefaultGdbCsrList(const IsaConfig& isa) {
  const std::span<const CsrMeta> builtins = CsrBank::BuiltinCsrs();
  std::vector<GdbCsrEntry> csrs;
  csrs.reserve(builtins.size());

  for (const CsrMeta& meta : builtins) {
    if (!CsrBank::IsImplementedForIsa(meta, isa)) {
      continue;
    }
    if (meta.name == nullptr || meta.name[0] == '\0') {
      continue;
    }
    csrs.push_back(GdbCsrEntry{meta.addr, meta.name});
  }

  return csrs;
}

std::unordered_map<std::string, std::string> BuildGdbTargetXmlMap(
    const IsaConfig& isa, std::span<const GdbCsrEntry> csrs) {
  std::unordered_map<std::string, std::string> xml_docs;
  const bool has_f = isa.Has(IsaExt::F);
  const bool has_d = isa.Has(IsaExt::D);

  // 1. Top-level `target.xml` tying together architecture and feature annexes.
  std::string target_xml =
      "<?xml version=\"1.0\"?>\n"
      "<!DOCTYPE target SYSTEM \"gdb-target.dtd\">\n"
      "<target version=\"1.0\">\n"
      "  <architecture>riscv:rv64</architecture>\n"
      "  <xi:include href=\"riscv-64bit-cpu.xml\"/>\n";
  if (has_f) {
    target_xml += "  <xi:include href=\"riscv-64bit-fpu.xml\"/>\n";
  }
  target_xml +=
      "  <xi:include href=\"riscv-64bit-virtual.xml\"/>\n"
      "  <xi:include href=\"riscv-64bit-csr.xml\"/>\n"
      "</target>\n";
  xml_docs["target.xml"] = std::move(target_xml);

  // 2. Core integer GPRs (`0..31`) + `pc` (`32`).
  static constexpr std::array<std::pair<const char*, const char*>, 33> kCpuRegs{{
      {"zero", "int"},    {"ra", "code_ptr"}, {"sp", "data_ptr"}, {"gp", "data_ptr"},
      {"tp", "data_ptr"}, {"t0", "int"},      {"t1", "int"},      {"t2", "int"},
      {"fp", "data_ptr"}, {"s1", "int"},      {"a0", "int"},      {"a1", "int"},
      {"a2", "int"},      {"a3", "int"},      {"a4", "int"},      {"a5", "int"},
      {"a6", "int"},      {"a7", "int"},      {"s2", "int"},      {"s3", "int"},
      {"s4", "int"},      {"s5", "int"},      {"s6", "int"},      {"s7", "int"},
      {"s8", "int"},      {"s9", "int"},      {"s10", "int"},     {"s11", "int"},
      {"t3", "int"},      {"t4", "int"},      {"t5", "int"},      {"t6", "int"},
      {"pc", "code_ptr"},
  }};

  std::string cpu_xml =
      "<?xml version=\"1.0\"?>\n"
      "<!DOCTYPE feature SYSTEM \"gdb-target.dtd\">\n"
      "<feature name=\"org.gnu.gdb.riscv.cpu\">\n";
  for (uint32_t i = 0; i < kCpuRegs.size(); ++i) {
    cpu_xml += fmt::format("  <reg name=\"{}\" bitsize=\"64\" type=\"{}\" regnum=\"{}\"/>\n",
                           kCpuRegs[i].first, kCpuRegs[i].second, i);
  }
  cpu_xml += "</feature>\n";
  xml_docs["riscv-64bit-cpu.xml"] = std::move(cpu_xml);

  // 3. Floating-point registers (`33..64`) when `IsaExt::F` is enabled.
  if (has_f) {
    static constexpr std::array<const char*, 32> kFprNames{
        "ft0", "ft1", "ft2", "ft3", "ft4",  "ft5",  "ft6", "ft7", "fs0",  "fs1",  "fa0",
        "fa1", "fa2", "fa3", "fa4", "fa5",  "fa6",  "fa7", "fs2", "fs3",  "fs4",  "fs5",
        "fs6", "fs7", "fs8", "fs9", "fs10", "fs11", "ft8", "ft9", "ft10", "ft11",
    };

    std::string fpu_xml =
        "<?xml version=\"1.0\"?>\n"
        "<!DOCTYPE feature SYSTEM \"gdb-target.dtd\">\n"
        "<feature name=\"org.gnu.gdb.riscv.fpu\">\n";
    if (has_d) {
      fpu_xml +=
          "  <union id=\"riscv_double\">\n"
          "    <field name=\"float\" type=\"ieee_single\"/>\n"
          "    <field name=\"double\" type=\"ieee_double\"/>\n"
          "  </union>\n";
    }
    for (uint32_t i = 0; i < kFprNames.size(); ++i) {
      if (has_d) {
        fpu_xml +=
            fmt::format("  <reg name=\"{}\" bitsize=\"64\" type=\"riscv_double\" regnum=\"{}\"/>\n",
                        kFprNames[i], kGdbRegFprBase + i);
      } else {
        fpu_xml +=
            fmt::format("  <reg name=\"{}\" bitsize=\"32\" type=\"ieee_single\" regnum=\"{}\"/>\n",
                        kFprNames[i], kGdbRegFprBase + i);
      }
    }
    fpu_xml += "</feature>\n";
    xml_docs["riscv-64bit-fpu.xml"] = std::move(fpu_xml);
  }

  // 4. Virtual privilege register (`priv` at regnum `65`).
  xml_docs["riscv-64bit-virtual.xml"] = fmt::format(
      "<?xml version=\"1.0\"?>\n"
      "<!DOCTYPE feature SYSTEM \"gdb-target.dtd\">\n"
      "<feature name=\"org.gnu.gdb.riscv.virtual\">\n"
      "  <reg name=\"priv\" bitsize=\"64\" regnum=\"{}\"/>\n"
      "</feature>\n",
      kGdbRegPriv);

  // 5. Architectural CSRs at canonical `65 + csr_addr`.
  std::string csr_xml =
      "<?xml version=\"1.0\"?>\n"
      "<!DOCTYPE feature SYSTEM \"gdb-target.dtd\">\n"
      "<feature name=\"org.gnu.gdb.riscv.csr\">\n";
  for (const GdbCsrEntry& entry : csrs) {
    if (entry.name == nullptr || entry.name[0] == '\0') {
      continue;
    }
    csr_xml += fmt::format("  <reg name=\"{}\" bitsize=\"64\" regnum=\"{}\"/>\n", entry.name,
                           kGdbRegCsrBase + static_cast<uint32_t>(entry.addr));
  }
  csr_xml += "</feature>\n";
  xml_docs["riscv-64bit-csr.xml"] = std::move(csr_xml);

  return xml_docs;
}

}  // namespace prism
