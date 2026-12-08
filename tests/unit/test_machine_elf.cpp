// =============================================================================
// tests/unit/test_machine_elf.cpp — ELF64 Loader & Machine Execution Tests
// =============================================================================

#include <gtest/gtest.h>

#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include <elfio/elfio.hpp>

#include "core/cpu_state.hpp"
#include "core/csr.hpp"
#include "core/status.hpp"
#include "core/types.hpp"
#include "devices/uart16550.hpp"
#include "jit/jit_target.hpp"
#include "loader/elf_loader.hpp"
#include "machine/machine.hpp"
#include "mmu/address_space.hpp"

namespace {

using prism::Addr;
using prism::AddressSpace;
using prism::LoadedElf;
using prism::Machine;
using prism::MachineConfig;
using prism::PrivMode;
using prism::RegIdx;

// Returns the execution modes available on this host (`IR_INTERP` + `JIT` when
// a native JIT backend is built; `IR_INTERP` alone on pre-6B `x86_64` hosts).
std::vector<MachineConfig::ExecMode> SupportedExecModes() {
  if (prism::HostHasJitBackend()) {
    return {MachineConfig::ExecMode::IR_INTERP, MachineConfig::ExecMode::JIT};
  }
  return {MachineConfig::ExecMode::IR_INTERP};
}

constexpr Addr kDramBase = 0x8000'0000ULL;
constexpr Addr kUartBase = 0x1000'0000ULL;
constexpr Addr kTohostAddr = 0x8000'1000ULL;

// -----------------------------------------------------------------------------
// Compact RV64 Instruction Encoders
// -----------------------------------------------------------------------------

constexpr uint32_t EncodeI(int32_t imm12, RegIdx rs1, uint32_t funct3, RegIdx rd, uint32_t opcode) {
  return ((static_cast<uint32_t>(imm12) & 0xFFFU) << 20) | (uint32_t{rs1 & 0x1FU} << 15) |
         ((funct3 & 0x7U) << 12) | (uint32_t{rd & 0x1FU} << 7) | (opcode & 0x7FU);
}

constexpr uint32_t EncodeS(int32_t imm12, RegIdx rs2, RegIdx rs1, uint32_t funct3,
                           uint32_t opcode) {
  const uint32_t u = static_cast<uint32_t>(imm12);
  return (((u >> 5) & 0x7FU) << 25) | (uint32_t{rs2 & 0x1FU} << 20) |
         (uint32_t{rs1 & 0x1FU} << 15) | ((funct3 & 0x7U) << 12) | ((u & 0x1FU) << 7) |
         (opcode & 0x7FU);
}

constexpr uint32_t EncodeB(int32_t imm13, RegIdx rs2, RegIdx rs1, uint32_t funct3,
                           uint32_t opcode) {
  const uint32_t u = static_cast<uint32_t>(imm13);
  return (((u >> 12) & 1U) << 31) | (((u >> 5) & 0x3FU) << 25) | (uint32_t{rs2 & 0x1FU} << 20) |
         (uint32_t{rs1 & 0x1FU} << 15) | ((funct3 & 0x7U) << 12) | (((u >> 1) & 0xFU) << 8) |
         (((u >> 11) & 1U) << 7) | (opcode & 0x7FU);
}

constexpr uint32_t EncodeU(uint32_t imm20, RegIdx rd, uint32_t opcode) {
  return ((imm20 & 0xFFFFFU) << 12) | (uint32_t{rd & 0x1FU} << 7) | (opcode & 0x7FU);
}

constexpr uint32_t EncodeJ(int32_t imm21, RegIdx rd, uint32_t opcode) {
  const uint32_t u = static_cast<uint32_t>(imm21);
  return (((u >> 20) & 1U) << 31) | (((u >> 1) & 0x3FFU) << 21) | (((u >> 11) & 1U) << 20) |
         (((u >> 12) & 0xFFU) << 12) | (uint32_t{rd & 0x1FU} << 7) | (opcode & 0x7FU);
}

constexpr uint32_t EncodeLui(uint32_t imm20, RegIdx rd) {
  return EncodeU(imm20, rd, 0x37U);
}
constexpr uint32_t EncodeAddi(int32_t imm12, RegIdx rs1, RegIdx rd) {
  return EncodeI(imm12, rs1, 0U, rd, 0x13U);
}
constexpr uint32_t EncodeSlli(uint32_t shamt, RegIdx rs1, RegIdx rd) {
  return EncodeI(static_cast<int32_t>(shamt & 0x3FU), rs1, 1U, rd, 0x13U);
}
constexpr uint32_t EncodeSrli(uint32_t shamt, RegIdx rs1, RegIdx rd) {
  return EncodeI(static_cast<int32_t>(shamt & 0x3FU), rs1, 5U, rd, 0x13U);
}
constexpr uint32_t EncodeSb(int32_t imm12, RegIdx rs2, RegIdx rs1) {
  return EncodeS(imm12, rs2, rs1, 0U, 0x23U);
}
constexpr uint32_t EncodeSd(int32_t imm12, RegIdx rs2, RegIdx rs1) {
  return EncodeS(imm12, rs2, rs1, 3U, 0x23U);
}
constexpr uint32_t EncodeLbu(int32_t imm12, RegIdx rs1, RegIdx rd) {
  return EncodeI(imm12, rs1, 4U, rd, 0x03U);
}
constexpr uint32_t EncodeSw(int32_t imm12, RegIdx rs2, RegIdx rs1) {
  return EncodeS(imm12, rs2, rs1, 2U, 0x23U);
}
constexpr uint32_t EncodeLw(int32_t imm12, RegIdx rs1, RegIdx rd) {
  return EncodeI(imm12, rs1, 2U, rd, 0x03U);
}
constexpr uint32_t EncodeBeq(int32_t imm13, RegIdx rs2, RegIdx rs1) {
  return EncodeB(imm13, rs2, rs1, 0U, 0x63U);
}
constexpr uint32_t EncodeJal(int32_t imm21, RegIdx rd) {
  return EncodeJ(imm21, rd, 0x6FU);
}

constexpr uint32_t EncodeCsrrw(RegIdx rd, uint16_t csr, RegIdx rs1) {
  return EncodeI(static_cast<int32_t>(csr), rs1, 1U, rd, 0x73U);
}
constexpr uint32_t EncodeCsrrs(RegIdx rd, uint16_t csr, RegIdx rs1) {
  return EncodeI(static_cast<int32_t>(csr), rs1, 2U, rd, 0x73U);
}
constexpr uint32_t EncodeCsrrsi(RegIdx rd, uint16_t csr, uint8_t zimm) {
  return EncodeI(static_cast<int32_t>(csr), static_cast<RegIdx>(zimm & 0x1FU), 6U, rd, 0x73U);
}

constexpr uint32_t EncodeMret() {
  return 0x3020'0073U;
}
constexpr uint32_t EncodeSret() {
  return 0x1020'0073U;
}
constexpr uint32_t EncodeWfi() {
  return 0x1050'0073U;
}
constexpr uint32_t EncodeSfenceVma() {
  return 0x1200'0073U;
}
constexpr uint32_t EncodeFenceI() {
  return 0x0000'100FU;
}
constexpr uint32_t EncodeJalr(int32_t imm12, RegIdx rs1, RegIdx rd) {
  return EncodeI(imm12, rs1, 0U, rd, 0x67U);
}

void PushU32(std::vector<uint8_t>& out, uint32_t v) {
  out.push_back(static_cast<uint8_t>(v & 0xFFU));
  out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFU));
  out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFU));
  out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFU));
}

// Emits instructions to materialize a 32-bit unsigned address >= 0x8000_0000
// (with bit 31 = 1) into `rd` without sign-extension into bits [63:32].
void EmitLoadU32Addr(std::vector<uint8_t>& out, RegIdx rd, uint32_t addr) {
  const uint32_t hi20 = (addr + 0x800U) >> 12;
  const int32_t lo12 = static_cast<int32_t>(addr) - static_cast<int32_t>(hi20 << 12);
  PushU32(out, EncodeLui(hi20, rd));
  if (lo12 != 0) {
    PushU32(out, EncodeAddi(lo12, rd, rd));
  }
  PushU32(out, EncodeSlli(32, rd, rd));
  PushU32(out, EncodeSrli(32, rd, rd));
}

// Emits a `uint64_t` immediate into `rd` using 12-bit/shift steps (clean for
// test constants such as `1 << 63` or `(1 << 63) | 5`).
void EmitLoadU64Const(std::vector<uint8_t>& out, RegIdx rd, uint64_t val) {
  // Simple bit-by-chunk construction using 11-bit chunks from MSB to LSB.
  PushU32(out, EncodeAddi(0, 0, rd));
  bool started = false;
  for (int shift = 55; shift >= 0; shift -= 11) {
    const uint32_t chunk = static_cast<uint32_t>((val >> shift) & 0x7FFULL);
    if (started) {
      PushU32(out, EncodeSlli(11, rd, rd));
    }
    if (chunk != 0 || started) {
      if (chunk != 0) {
        PushU32(out, EncodeAddi(static_cast<int32_t>(chunk), rd, rd));
      }
      started = true;
    }
  }
  if (!started) {
    // val == 0, already zeroed above.
  }
}

struct TempElfFile {
  std::filesystem::path path;

  explicit TempElfFile(const std::string& name) {
    path = std::filesystem::temp_directory_path() / ("prism_rv_test_" + name + ".elf");
    std::filesystem::remove(path);
  }

  ~TempElfFile() { std::filesystem::remove(path); }
};

void WriteRv64Elf(const std::filesystem::path& path, Addr entry_pc, Addr segment_paddr,
                  Addr segment_vaddr, const std::vector<uint8_t>& code_bytes,
                  uint64_t extra_bss_bytes = 0, std::optional<Addr> tohost_addr = std::nullopt,
                  unsigned char elf_class = ELFIO::ELFCLASS64,
                  ELFIO::Elf_Half machine = ELFIO::EM_RISCV) {
  ELFIO::elfio writer;
  writer.create(elf_class, ELFIO::ELFDATA2LSB);
  writer.set_os_abi(ELFIO::ELFOSABI_NONE);
  writer.set_type(ELFIO::ET_EXEC);
  writer.set_machine(machine);
  writer.set_entry(entry_pc);

  ELFIO::section* text_sec = writer.sections.add(".text");
  text_sec->set_type(ELFIO::SHT_PROGBITS);
  text_sec->set_flags(ELFIO::SHF_ALLOC | ELFIO::SHF_EXECINSTR);
  text_sec->set_addr_align(4);
  text_sec->set_address(segment_vaddr);
  text_sec->set_data(reinterpret_cast<const char*>(code_bytes.data()),
                     static_cast<ELFIO::Elf_Word>(code_bytes.size()));

  ELFIO::segment* load_seg = writer.segments.add();
  load_seg->set_type(ELFIO::PT_LOAD);
  load_seg->set_virtual_address(segment_vaddr);
  load_seg->set_physical_address(segment_paddr);
  load_seg->set_flags(ELFIO::PF_R | ELFIO::PF_W | ELFIO::PF_X);
  load_seg->set_align(0x1000);
  load_seg->add_section_index(text_sec->get_index(), text_sec->get_addr_align());
  if (extra_bss_bytes > 0) {
    load_seg->set_memory_size(code_bytes.size() + extra_bss_bytes);
  }

  if (tohost_addr.has_value()) {
    ELFIO::section* str_sec = writer.sections.add(".strtab");
    str_sec->set_type(ELFIO::SHT_STRTAB);

    ELFIO::section* sym_sec = writer.sections.add(".symtab");
    sym_sec->set_type(ELFIO::SHT_SYMTAB);
    sym_sec->set_addr_align(8);
    sym_sec->set_entry_size(writer.get_default_entry_size(ELFIO::SHT_SYMTAB));
    sym_sec->set_link(str_sec->get_index());
    sym_sec->set_info(1);

    ELFIO::string_section_accessor str_writer(str_sec);
    ELFIO::symbol_section_accessor sym_writer(writer, sym_sec);
    sym_writer.add_symbol(str_writer, "tohost", *tohost_addr, 8, ELFIO::STB_GLOBAL,
                          ELFIO::STT_OBJECT, 0, text_sec->get_index());
  }

  ASSERT_TRUE(writer.save(path.string()));
}

TEST(ElfLoaderTest, LoadsPtLoadSegmentsZeroFillsBssAndExtractsTohost) {
  TempElfFile elf_file("loader_valid");
  const std::vector<uint8_t> code = {0x13, 0x00, 0x00, 0x00, 0x73, 0x00, 0x00, 0x00};
  WriteRv64Elf(elf_file.path, kDramBase, kDramBase, kDramBase, code, /*extra_bss_bytes=*/64,
               kTohostAddr);

  AddressSpace bus(kDramBase, 1024ULL * 1024ULL);
  // Pre-fill DRAM after code with non-zero bytes to prove `.bss` is zeroed.
  uint8_t* bss_ptr = bus.DramHostPtr(kDramBase + code.size(), 64);
  ASSERT_NE(bss_ptr, nullptr);
  std::memset(bss_ptr, 0xAA, 64);

  const auto loaded_res = prism::LoadElf64(elf_file.path.string(), bus);
  ASSERT_TRUE(loaded_res.IsOk()) << loaded_res.GetStatus().Message();
  const LoadedElf& loaded = loaded_res.Value();
  EXPECT_EQ(loaded.entry_pc, kDramBase);
  ASSERT_TRUE(loaded.tohost_addr.has_value());
  EXPECT_EQ(*loaded.tohost_addr, kTohostAddr);

  uint64_t word = 0;
  ASSERT_TRUE(bus.ReadPhys(kDramBase, 8, word));
  EXPECT_EQ(word, 0x00000073'00000013ULL);

  for (size_t i = 0; i < 64; ++i) {
    uint64_t b = 0xFF;
    ASSERT_TRUE(bus.ReadPhys(kDramBase + code.size() + i, 1, b));
    EXPECT_EQ(b, 0ULL) << "bss offset " << i;
  }
}

TEST(ElfLoaderTest, RejectsMissingOrInvalidElfAndHandlesMissingTohost) {
  AddressSpace bus(kDramBase, 1024ULL * 1024ULL);
  const auto missing = prism::LoadElf64("/nonexistent/path/to/kernel.elf", bus);
  EXPECT_FALSE(missing.IsOk());
  EXPECT_EQ(missing.GetStatus().Code(), prism::ErrorCode::IO_ERROR);

  TempElfFile no_tohost("no_tohost");
  WriteRv64Elf(no_tohost.path, kDramBase, kDramBase, kDramBase, {0x13, 0x00, 0x00, 0x00}, 0,
               std::nullopt);
  const auto loaded_res = prism::LoadElf64(no_tohost.path.string(), bus);
  ASSERT_TRUE(loaded_res.IsOk()) << loaded_res.GetStatus().Message();
  const LoadedElf& loaded = loaded_res.Value();
  EXPECT_EQ(loaded.entry_pc, kDramBase);
  EXPECT_FALSE(loaded.tohost_addr.has_value());

  TempElfFile elf32("elf32");
  WriteRv64Elf(elf32.path, kDramBase, kDramBase, kDramBase, {0x13, 0x00, 0x00, 0x00}, 0,
               std::nullopt, ELFIO::ELFCLASS32, ELFIO::EM_RISCV);
  const auto elf32_res = prism::LoadElf64(elf32.path.string(), bus);
  EXPECT_FALSE(elf32_res.IsOk());
  EXPECT_EQ(elf32_res.GetStatus().Code(), prism::ErrorCode::ELF_ERROR);

  TempElfFile wrong_arch("wrong_arch");
  WriteRv64Elf(wrong_arch.path, kDramBase, kDramBase, kDramBase, {0x90, 0x90, 0x90, 0x90}, 0,
               std::nullopt, ELFIO::ELFCLASS64, ELFIO::EM_X86_64);
  const auto wrong_arch_res = prism::LoadElf64(wrong_arch.path.string(), bus);
  EXPECT_FALSE(wrong_arch_res.IsOk());
  EXPECT_EQ(wrong_arch_res.GetStatus().Code(), prism::ErrorCode::ELF_ERROR);

  TempElfFile out_of_ram("out_of_ram");
  WriteRv64Elf(out_of_ram.path, kDramBase + 0x1000'0000ULL, kDramBase + 0x1000'0000ULL,
               kDramBase + 0x1000'0000ULL, {0x13, 0x00, 0x00, 0x00});
  const auto out_of_ram_res = prism::LoadElf64(out_of_ram.path.string(), bus);
  EXPECT_FALSE(out_of_ram_res.IsOk());
  EXPECT_EQ(out_of_ram_res.GetStatus().Code(), prism::ErrorCode::ELF_ERROR);
}

TEST(MachineElfTest, HelloUartAndHtifPassInIrInterpAndJit) {
  TempElfFile elf_file("hello_uart");

  // RV64 program at 0x8000_0000:
  //   Write "Hi\n" to UART0 (0x1000_0000), write `1` to `tohost` (0x8000_1000), spin `j .`.
  std::vector<uint8_t> code;
  PushU32(code, EncodeLui(static_cast<uint32_t>(kUartBase >> 12), 10));  // x10 = 0x1000_0000
  PushU32(code, EncodeAddi('H', 0, 12));
  PushU32(code, EncodeSb(0, 12, 10));
  PushU32(code, EncodeAddi('i', 0, 12));
  PushU32(code, EncodeSb(0, 12, 10));
  PushU32(code, EncodeAddi('\n', 0, 12));
  PushU32(code, EncodeSb(0, 12, 10));

  EmitLoadU32Addr(code, 11, static_cast<uint32_t>(kTohostAddr));
  PushU32(code, EncodeAddi(1, 0, 12));
  PushU32(code, EncodeSd(0, 12, 11));
  PushU32(code, EncodeJal(0, 0));  // j .

  WriteRv64Elf(elf_file.path, kDramBase, kDramBase, kDramBase, code, /*extra_bss_bytes=*/0x2000,
               kTohostAddr);

  for (const auto mode : SupportedExecModes()) {
    std::string uart_out;
    MachineConfig cfg;
    cfg.kernel_path = elf_file.path.string();
    cfg.ram_mb = 4;
    cfg.exec_mode = mode;
    cfg.enable_htif = true;
    cfg.enable_stdin = false;
    cfg.uart_tx_callback = [&uart_out](uint8_t b) { uart_out.push_back(static_cast<char>(b)); };

    auto machine_res = Machine::Create(cfg);
    ASSERT_TRUE(machine_res.IsOk()) << machine_res.GetStatus().Message();
    Machine& machine = *machine_res.Value();
    const auto exit_res = machine.Run();
    ASSERT_TRUE(exit_res.IsOk()) << exit_res.GetStatus().Message();
    EXPECT_EQ(exit_res.Value(), 0);
    EXPECT_EQ(uart_out, "Hi\n");
    EXPECT_GT(machine.Stats().guest_insns, 0ULL);
    if (mode == MachineConfig::ExecMode::JIT) {
      EXPECT_GT(machine.Stats().tbs_compiled, 0ULL);
    }
  }
}

TEST(MachineElfTest, SupervisorSstcTimerInterruptViaWfiInIrInterpAndJit) {
  TempElfFile elf_file("sstc_timer");

  // Layout inside DRAM starting at 0x8000_0000:
  //   0x8000_0000: M-mode setup -> delegates STIP, sets stvec=0x8000_0100,
  //                mcounteren=7, menvcfg.STCE=1, stimecmp = time + 50,
  //                sie = STIE, MPP = Supervisor, mepc = 0x8000_0080, mret.
  //   0x8000_0080: S-mode entry -> x20=0, enable sstatus.SIE, `wfi` loop until
  //                x20 != 0, write 'D' to UART0, write `1` to `tohost`, spin.
  //   0x8000_0100: S-mode trap handler -> check scause == (1<<63)|5, set
  //                stimecmp = -1, write 'T' to UART0, x20 = 1, sret.
  constexpr Addr kSModeEntry = kDramBase + 0x80ULL;
  constexpr Addr kSTrapVec = kDramBase + 0x100ULL;

  std::vector<uint8_t> image(0x200, 0);
  auto write_prog = [&](Addr addr, const std::vector<uint8_t>& bytes) {
    const size_t off = static_cast<size_t>(addr - kDramBase);
    ASSERT_LE(off + bytes.size(), image.size());
    std::memcpy(image.data() + off, bytes.data(), bytes.size());
  };

  // 1. M-mode boot code at 0x8000_0000.
  {
    std::vector<uint8_t> m_code;
    // mideleg = (1 << 5) = 32
    PushU32(m_code, EncodeAddi(32, 0, 5));
    PushU32(m_code, EncodeCsrrw(0, prism::csr::kMideleg, 5));
    // stvec = 0x8000_0100
    EmitLoadU32Addr(m_code, 5, static_cast<uint32_t>(kSTrapVec));
    PushU32(m_code, EncodeCsrrw(0, prism::csr::kStvec, 5));
    // mcounteren = 7
    PushU32(m_code, EncodeAddi(7, 0, 5));
    PushU32(m_code, EncodeCsrrw(0, prism::csr::kMcounteren, 5));
    // menvcfg = (1ULL << 63) (STCE)
    PushU32(m_code, EncodeAddi(1, 0, 5));
    PushU32(m_code, EncodeSlli(63, 5, 5));
    PushU32(m_code, EncodeCsrrw(0, prism::csr::kMenvcfg, 5));
    // stimecmp = time + 50
    PushU32(m_code, EncodeCsrrs(5, prism::csr::kTime, 0));
    PushU32(m_code, EncodeAddi(50, 5, 5));
    PushU32(m_code, EncodeCsrrw(0, prism::csr::kStimecmp, 5));
    // sie = (1 << 5) = 32
    PushU32(m_code, EncodeAddi(32, 0, 5));
    PushU32(m_code, EncodeCsrrw(0, prism::csr::kSie, 5));
    // mstatus.MPP = Supervisor (1 << 11 = 0x800)
    PushU32(m_code, EncodeAddi(1, 0, 5));
    PushU32(m_code, EncodeSlli(11, 5, 5));
    PushU32(m_code, EncodeCsrrw(0, prism::csr::kMstatus, 5));
    // mepc = 0x8000_0080
    EmitLoadU32Addr(m_code, 5, static_cast<uint32_t>(kSModeEntry));
    PushU32(m_code, EncodeCsrrw(0, prism::csr::kMepc, 5));
    PushU32(m_code, EncodeMret());

    ASSERT_LE(m_code.size(), 0x80U);
    write_prog(kDramBase, m_code);
  }

  // 2. S-mode main at 0x8000_0080.
  {
    std::vector<uint8_t> s_code;
    PushU32(s_code, EncodeAddi(0, 0, 20));                            // x20 = 0
    PushU32(s_code, EncodeCsrrsi(0, prism::csr::kSstatus, 1U << 1));  // sstatus.SIE = 1
    const size_t loop_off = s_code.size();
    PushU32(s_code, EncodeWfi());
    // beq x20, x0, loop_off (backwards 4 bytes)
    PushU32(s_code, EncodeBeq(-static_cast<int32_t>(s_code.size() - loop_off), 0, 20));
    // Write 'D' to UART0
    PushU32(s_code, EncodeLui(static_cast<uint32_t>(kUartBase >> 12), 10));
    PushU32(s_code, EncodeAddi('D', 0, 12));
    PushU32(s_code, EncodeSb(0, 12, 10));
    // Write 1 to tohost
    EmitLoadU32Addr(s_code, 11, static_cast<uint32_t>(kTohostAddr));
    PushU32(s_code, EncodeAddi(1, 0, 12));
    PushU32(s_code, EncodeSd(0, 12, 11));
    PushU32(s_code, EncodeJal(0, 0));

    ASSERT_LE(s_code.size(), 0x80U);
    write_prog(kSModeEntry, s_code);
  }

  // 3. S-mode trap handler at 0x8000_0100.
  {
    std::vector<uint8_t> trap_code;
    // x6 = scause; x7 = (1ULL << 63) | 5
    PushU32(trap_code, EncodeCsrrs(6, prism::csr::kScause, 0));
    EmitLoadU64Const(trap_code, 7, (uint64_t{1} << 63) | 5ULL);
    const size_t beq_pos = trap_code.size();
    PushU32(trap_code, 0);  // Patched below once failure path size is known.
    // Failure path: write (2 << 1) | 1 = 5 to tohost and spin.
    EmitLoadU32Addr(trap_code, 11, static_cast<uint32_t>(kTohostAddr));
    PushU32(trap_code, EncodeAddi(5, 0, 12));
    PushU32(trap_code, EncodeSd(0, 12, 11));
    PushU32(trap_code, EncodeJal(0, 0));
    const int32_t skip_off = static_cast<int32_t>(trap_code.size() - beq_pos);
    const uint32_t beq_insn = EncodeBeq(skip_off, 7, 6);
    std::memcpy(trap_code.data() + beq_pos, &beq_insn, sizeof(beq_insn));
    // Clear STIP by setting stimecmp = -1
    PushU32(trap_code, EncodeAddi(-1, 0, 6));
    PushU32(trap_code, EncodeCsrrw(0, prism::csr::kStimecmp, 6));
    // Write 'T' to UART0
    PushU32(trap_code, EncodeLui(static_cast<uint32_t>(kUartBase >> 12), 10));
    PushU32(trap_code, EncodeAddi('T', 0, 12));
    PushU32(trap_code, EncodeSb(0, 12, 10));
    // Set x20 = 1 and sret
    PushU32(trap_code, EncodeAddi(1, 0, 20));
    PushU32(trap_code, EncodeSret());

    write_prog(kSTrapVec, trap_code);
  }

  WriteRv64Elf(elf_file.path, kDramBase, kDramBase, kDramBase, image,
               /*extra_bss_bytes=*/0x2000, kTohostAddr);

  for (const auto mode : SupportedExecModes()) {
    std::string uart_out;
    MachineConfig cfg;
    cfg.kernel_path = elf_file.path.string();
    cfg.ram_mb = 4;
    cfg.exec_mode = mode;
    cfg.enable_htif = true;
    cfg.enable_stdin = false;
    cfg.uart_tx_callback = [&uart_out](uint8_t b) { uart_out.push_back(static_cast<char>(b)); };

    auto machine_res = Machine::Create(cfg);
    ASSERT_TRUE(machine_res.IsOk()) << machine_res.GetStatus().Message();
    Machine& machine = *machine_res.Value();
    const auto exit_res = machine.Run();
    ASSERT_TRUE(exit_res.IsOk()) << exit_res.GetStatus().Message();
    EXPECT_EQ(exit_res.Value(), 0);
    EXPECT_EQ(uart_out, "TD");
    EXPECT_EQ(machine.Cpu().priv, PrivMode::SUPERVISOR);
    EXPECT_GT(machine.Stats().guest_insns, 0ULL);
  }
}

TEST(MachineElfTest, HtifFailureCodeAndMaxInsnsTermination) {
  TempElfFile fail_elf("htif_fail");
  {
    std::vector<uint8_t> code;
    EmitLoadU32Addr(code, 11, static_cast<uint32_t>(kTohostAddr));
    PushU32(code, EncodeAddi((5 << 1) | 1, 0, 12));  // exit code 5
    PushU32(code, EncodeSd(0, 12, 11));
    PushU32(code, EncodeJal(0, 0));
    WriteRv64Elf(fail_elf.path, kDramBase, kDramBase, kDramBase, code, 0x2000, kTohostAddr);
  }

  for (const auto mode : SupportedExecModes()) {
    MachineConfig cfg;
    cfg.kernel_path = fail_elf.path.string();
    cfg.ram_mb = 4;
    cfg.exec_mode = mode;
    cfg.enable_htif = true;
    cfg.enable_stdin = false;

    auto machine_res = Machine::Create(cfg);
    ASSERT_TRUE(machine_res.IsOk()) << machine_res.GetStatus().Message();
    const auto run_res = machine_res.Value()->Run();
    ASSERT_TRUE(run_res.IsOk()) << run_res.GetStatus().Message();
    EXPECT_EQ(run_res.Value(), 5);
  }

  TempElfFile spin_elf("max_insns");
  {
    std::vector<uint8_t> code;
    PushU32(code, EncodeAddi(1, 10, 10));
    PushU32(code, EncodeJal(-4, 0));  // loop forever
    WriteRv64Elf(spin_elf.path, kDramBase, kDramBase, kDramBase, code);
  }

  for (const auto mode : SupportedExecModes()) {
    MachineConfig cfg;
    cfg.kernel_path = spin_elf.path.string();
    cfg.ram_mb = 4;
    cfg.exec_mode = mode;
    cfg.enable_htif = false;
    cfg.enable_stdin = false;
    cfg.max_insns = 150;

    auto machine_res = Machine::Create(cfg);
    ASSERT_TRUE(machine_res.IsOk()) << machine_res.GetStatus().Message();
    Machine& machine = *machine_res.Value();
    const auto run_res = machine.Run();
    ASSERT_TRUE(run_res.IsOk()) << run_res.GetStatus().Message();
    EXPECT_EQ(run_res.Value(), 0);
    EXPECT_GE(machine.Stats().guest_insns, 150ULL);
    EXPECT_LE(machine.Stats().guest_insns, 300ULL);
  }
}

TEST(MachineElfTest, UartRxInterruptViaPlicInSupervisorMode) {
  TempElfFile elf_file("uart_plic_rx");

  // Boots in M-mode -> delegates SEI (bit 9) to S-mode -> enables PLIC IRQ 10
  // for context 1 (S-mode) with priority 1 & threshold 0 -> enables UART IER.RX
  // -> drops to S-mode with SIE=1 -> executes WFI -> trap handler reads UART RBR,
  // echoes byte to THR, claims & completes IRQ 10, sets x20=1 -> S-mode exits
  // via tohost=1.
  constexpr Addr kSModeEntry = kDramBase + 0x80ULL;
  constexpr Addr kSTrapVec = kDramBase + 0x100ULL;
  constexpr Addr kPlicBase = 0x0C00'0000ULL;

  std::vector<uint8_t> image(0x200, 0);
  auto write_prog = [&](Addr addr, const std::vector<uint8_t>& bytes) {
    const size_t off = static_cast<size_t>(addr - kDramBase);
    ASSERT_LE(off + bytes.size(), image.size());
    std::memcpy(image.data() + off, bytes.data(), bytes.size());
  };

  {
    std::vector<uint8_t> m_code;
    // mideleg = (1 << 9) = 512 (SEIP)
    PushU32(m_code, EncodeAddi(512, 0, 5));
    PushU32(m_code, EncodeCsrrw(0, prism::csr::kMideleg, 5));
    // stvec = kSTrapVec
    EmitLoadU32Addr(m_code, 5, static_cast<uint32_t>(kSTrapVec));
    PushU32(m_code, EncodeCsrrw(0, prism::csr::kStvec, 5));
    // sie = (1 << 9) = 512 (SEIE)
    PushU32(m_code, EncodeAddi(512, 0, 5));
    PushU32(m_code, EncodeCsrrw(0, prism::csr::kSie, 5));
    // mstatus.MPP = Supervisor (1 << 11)
    PushU32(m_code, EncodeAddi(1, 0, 5));
    PushU32(m_code, EncodeSlli(11, 5, 5));
    PushU32(m_code, EncodeCsrrw(0, prism::csr::kMstatus, 5));
    // mepc = kSModeEntry; mret
    EmitLoadU32Addr(m_code, 5, static_cast<uint32_t>(kSModeEntry));
    PushU32(m_code, EncodeCsrrw(0, prism::csr::kMepc, 5));
    PushU32(m_code, EncodeMret());
    ASSERT_LE(m_code.size(), 0x80U);
    write_prog(kDramBase, m_code);
  }

  {
    std::vector<uint8_t> s_code;
    // Enable PLIC priority[10] = 1 at 0x0C00_0028
    PushU32(s_code, EncodeLui(static_cast<uint32_t>(kPlicBase >> 12), 14));
    PushU32(s_code, EncodeAddi(1, 0, 5));
    PushU32(s_code, EncodeSw(0x28, 5, 14));
    // Enable PLIC S-mode enable bit 10 at 0x0C00_2080
    PushU32(s_code, EncodeLui(static_cast<uint32_t>((kPlicBase + 0x2000ULL) >> 12), 15));
    PushU32(s_code, EncodeAddi(1 << 10, 0, 5));
    PushU32(s_code, EncodeSw(0x80, 5, 15));
    // S-mode threshold = 0 at 0x0C20_1000
    PushU32(s_code, EncodeLui(static_cast<uint32_t>((kPlicBase + 0x201000ULL) >> 12), 16));
    PushU32(s_code, EncodeSw(0, 0, 16));
    // Enable UART0 IER.RX (bit 0 = 1) at 0x1000_0001
    PushU32(s_code, EncodeLui(static_cast<uint32_t>(kUartBase >> 12), 10));
    PushU32(s_code, EncodeAddi(1, 0, 5));
    PushU32(s_code, EncodeSb(1, 5, 10));
    // Wait for interrupt (`while (x20 == 0) wfi;`)
    PushU32(s_code, EncodeAddi(0, 0, 20));
    PushU32(s_code, EncodeCsrrsi(0, prism::csr::kSstatus, 1U << 1));
    PushU32(s_code, EncodeB(12, 0, 20, 1U, 0x63U));  // bne x20, x0, +12 (skip wfi+j)
    PushU32(s_code, EncodeWfi());
    PushU32(s_code, EncodeJal(-8, 0));
    // Exit via tohost = 1
    EmitLoadU32Addr(s_code, 11, static_cast<uint32_t>(kTohostAddr));
    PushU32(s_code, EncodeAddi(1, 0, 12));
    PushU32(s_code, EncodeSd(0, 12, 11));
    PushU32(s_code, EncodeJal(0, 0));
    ASSERT_LE(s_code.size(), 0x80U);
    write_prog(kSModeEntry, s_code);
  }

  {
    std::vector<uint8_t> trap_code;
    // Claim PLIC S-mode IRQ at 0x0C20_1004
    PushU32(trap_code, EncodeLui(static_cast<uint32_t>((kPlicBase + 0x201000ULL) >> 12), 16));
    PushU32(trap_code, EncodeLw(4, 16, 6));  // x6 = irq (10)
    // Read UART RBR and echo to THR
    PushU32(trap_code, EncodeLui(static_cast<uint32_t>(kUartBase >> 12), 10));
    PushU32(trap_code, EncodeLbu(0, 10, 7));
    PushU32(trap_code, EncodeSb(0, 7, 10));
    // Complete PLIC IRQ
    PushU32(trap_code, EncodeSw(4, 6, 16));
    PushU32(trap_code, EncodeAddi(1, 0, 20));
    PushU32(trap_code, EncodeSret());
    write_prog(kSTrapVec, trap_code);
  }

  WriteRv64Elf(elf_file.path, kDramBase, kDramBase, kDramBase, image, 0x2000, kTohostAddr);

  for (const auto mode : SupportedExecModes()) {
    std::string uart_out;
    MachineConfig cfg;
    cfg.kernel_path = elf_file.path.string();
    cfg.ram_mb = 4;
    cfg.exec_mode = mode;
    cfg.enable_htif = true;
    cfg.enable_stdin = false;
    cfg.uart_tx_callback = [&uart_out](uint8_t b) { uart_out.push_back(static_cast<char>(b)); };

    auto machine_res = Machine::Create(cfg);
    ASSERT_TRUE(machine_res.IsOk()) << machine_res.GetStatus().Message();
    Machine& machine = *machine_res.Value();
    // Inject byte into UART RX FIFO before starting run(); once guest enables
    // IER.RX + PLIC + SIE, SEIP fires immediately.
    machine.Uart().PushRxByte('Z');
    const auto run_res = machine.Run();
    ASSERT_TRUE(run_res.IsOk()) << run_res.GetStatus().Message();
    EXPECT_EQ(run_res.Value(), 0);
    EXPECT_EQ(uart_out, "Z");
    uint64_t tohost_val = 0;
    ASSERT_TRUE(machine.Bus().ReadPhys(kTohostAddr, 8, tohost_val));
    EXPECT_EQ(tohost_val, 1ULL);
  }
}

TEST(MachineElfTest, Sv39PagingSmcAndFenceIInIrInterpAndJit) {
  TempElfFile elf_file("sv39_smc");

  constexpr Addr kSModeEntry = kDramBase + 0x80ULL;
  constexpr Addr kTargetFn = kDramBase + 0x200ULL;
  constexpr Addr kRootPtAddr = kDramBase + 0x4000ULL;

  std::vector<uint8_t> image(0x300, 0);
  auto write_prog = [&](Addr addr, const std::vector<uint8_t>& bytes) {
    const size_t off = static_cast<size_t>(addr - kDramBase);
    ASSERT_LE(off + bytes.size(), image.size());
    std::memcpy(image.data() + off, bytes.data(), bytes.size());
  };

  // M-mode boot: populate Sv39 1 GiB leaf gigapages in L2 table at `kRootPtAddr`:
  //   L2[0] -> 0x0000_0000..0x3FFF_FFFF (V|R|W|A|D = 0xCF, covers UART0)
  //   L2[2] -> 0x8000_0000..0xBFFF_FFFF (V|R|W|X|A|D = 0xEF, covers DRAM)
  {
    std::vector<uint8_t> m_code;
    EmitLoadU32Addr(m_code, 14, static_cast<uint32_t>(kRootPtAddr));
    PushU32(m_code, EncodeAddi(0xCF, 0, 5));
    PushU32(m_code, EncodeSd(0, 5, 14));
    EmitLoadU64Const(m_code, 5, ((kDramBase >> 12) << 10) | 0xEFULL);
    PushU32(m_code, EncodeSd(16, 5, 14));  // index 2 * 8 = 16

    // satp = (8ULL << 60) | (kRootPtAddr >> 12)
    EmitLoadU64Const(m_code, 5, (8ULL << 60) | (kRootPtAddr >> 12));
    PushU32(m_code, EncodeCsrrw(0, prism::csr::kSatp, 5));

    // mstatus.MPP = Supervisor (1 << 11)
    PushU32(m_code, EncodeAddi(1, 0, 5));
    PushU32(m_code, EncodeSlli(11, 5, 5));
    PushU32(m_code, EncodeCsrrw(0, prism::csr::kMstatus, 5));

    EmitLoadU32Addr(m_code, 5, static_cast<uint32_t>(kSModeEntry));
    PushU32(m_code, EncodeCsrrw(0, prism::csr::kMepc, 5));
    PushU32(m_code, EncodeMret());

    ASSERT_LE(m_code.size(), 0x80U);
    write_prog(kDramBase, m_code);
  }

  // S-mode main under Sv39: `sfence.vma`, call target ('1'), patch + `fence.i` + call ('2'),
  // patch without `fence.i` + call ('3'), exit via `tohost = 1`.
  {
    std::vector<uint8_t> s_code;
    PushU32(s_code, EncodeSfenceVma());
    PushU32(s_code, EncodeLui(static_cast<uint32_t>(kUartBase >> 12), 10));
    EmitLoadU32Addr(s_code, 15, static_cast<uint32_t>(kTargetFn));

    PushU32(s_code, EncodeJalr(0, 15, 1));  // writes '1'

    EmitLoadU64Const(s_code, 13, EncodeAddi('2', 0, 12));
    PushU32(s_code, EncodeSw(0, 13, 15));
    PushU32(s_code, EncodeFenceI());
    PushU32(s_code, EncodeJalr(0, 15, 1));  // writes '2'

    EmitLoadU64Const(s_code, 13, EncodeAddi('3', 0, 12));
    PushU32(s_code, EncodeSw(0, 13, 15));   // SMC without fence.i
    PushU32(s_code, EncodeJalr(0, 15, 1));  // writes '3'

    EmitLoadU32Addr(s_code, 11, static_cast<uint32_t>(kTohostAddr));
    PushU32(s_code, EncodeAddi(1, 0, 12));
    PushU32(s_code, EncodeSd(0, 12, 11));
    PushU32(s_code, EncodeJal(0, 0));

    ASSERT_LE(s_code.size(), 0x180U);
    write_prog(kSModeEntry, s_code);
  }

  // Target function at `0x8000_0200`: `addi x12, x0, '1'; sb x12, 0(x10); ret`.
  {
    std::vector<uint8_t> fn_code;
    PushU32(fn_code, EncodeAddi('1', 0, 12));
    PushU32(fn_code, EncodeSb(0, 12, 10));
    PushU32(fn_code, EncodeJalr(0, 1, 0));
    write_prog(kTargetFn, fn_code);
  }

  WriteRv64Elf(elf_file.path, kDramBase, kDramBase, kDramBase, image, 0x5000, kTohostAddr);

  for (const auto mode : SupportedExecModes()) {
    std::string uart_out;
    MachineConfig cfg;
    cfg.kernel_path = elf_file.path.string();
    cfg.ram_mb = 4;
    cfg.exec_mode = mode;
    cfg.enable_htif = true;
    cfg.enable_stdin = false;
    cfg.uart_tx_callback = [&uart_out](uint8_t b) { uart_out.push_back(static_cast<char>(b)); };

    auto machine_res = Machine::Create(cfg);
    ASSERT_TRUE(machine_res.IsOk()) << machine_res.GetStatus().Message();
    Machine& machine = *machine_res.Value();
    const auto run_res = machine.Run();
    ASSERT_TRUE(run_res.IsOk()) << run_res.GetStatus().Message();
    EXPECT_EQ(run_res.Value(), 0);
    EXPECT_EQ(uart_out, "123");
    if (mode == MachineConfig::ExecMode::JIT) {
      EXPECT_EQ(machine.Stats().code_cache_flushes, 0ULL);
      EXPECT_GE(machine.Stats().page_invalidations, 2ULL);
    }
  }
}

TEST(MachineElfTest, FenceIWithoutSmcPreservesCodeCacheAndTracksTlbHits) {
  TempElfFile elf_file("fence_i_tlb_hits");

  constexpr Addr kDataAddr = kDramBase + 0x2000ULL;
  std::vector<uint8_t> code;
  // x10 = kDataAddr, x11 = 64 (loop count), x12 = 0 (sum)
  EmitLoadU32Addr(code, 10, static_cast<uint32_t>(kDataAddr));
  PushU32(code, EncodeAddi(64, 0, 11));
  PushU32(code, EncodeAddi(0, 0, 12));

  // loop: sd x11, 0(x10); lw x13, 0(x10); addw x12, x12, x13; fence.i; addi x11, x11, -1;
  //       bne x11, x0, loop
  const size_t loop_off = code.size();
  PushU32(code, EncodeSd(0, 11, 10));
  PushU32(code, EncodeLw(0, 10, 13));
  // addw x12, x12, x13 -> funct7=0, rs2=13, rs1=12, funct3=0, rd=12, opcode=0x3B
  PushU32(code, (13U << 20) | (12U << 15) | (12U << 7) | 0x3BU);
  PushU32(code, EncodeFenceI());
  PushU32(code, EncodeAddi(-1, 11, 11));
  // bne x11, x0, loop (funct3 = 1)
  const int32_t loop_rel = static_cast<int32_t>(loop_off) - static_cast<int32_t>(code.size());
  PushU32(code, EncodeB(loop_rel, 0, 11, 1U, 0x63U));

  // Write sum into kDataAddr + 8, then tohost = 1.
  PushU32(code, EncodeSd(8, 12, 10));
  EmitLoadU32Addr(code, 14, static_cast<uint32_t>(kTohostAddr));
  PushU32(code, EncodeAddi(1, 0, 15));
  PushU32(code, EncodeSd(0, 15, 14));
  PushU32(code, EncodeJal(0, 0));

  WriteRv64Elf(elf_file.path, kDramBase, kDramBase, kDramBase, code, 0x4000, kTohostAddr);

  MachineConfig cfg;
  cfg.kernel_path = elf_file.path.string();
  cfg.ram_mb = 4;
  cfg.exec_mode = MachineConfig::ExecMode::JIT;
  cfg.enable_inline_stats = true;
  cfg.enable_htif = true;
  cfg.enable_stdin = false;

  if (!prism::HostHasJitBackend()) {
    GTEST_SKIP() << "Host JIT backend not yet implemented for this architecture";
  }

  auto machine_res = Machine::Create(cfg);
  ASSERT_TRUE(machine_res.IsOk()) << machine_res.GetStatus().Message();
  Machine& machine = *machine_res.Value();
  const auto run_res = machine.Run();
  ASSERT_TRUE(run_res.IsOk()) << run_res.GetStatus().Message();
  EXPECT_EQ(run_res.Value(), 0);

  uint64_t sum = 0;
  ASSERT_TRUE(machine.Bus().ReadPhys(kDataAddr + 8ULL, 8, sum));
  EXPECT_EQ(sum, 64ULL * 65ULL / 2ULL);
  EXPECT_EQ(machine.Stats().code_cache_flushes, 0ULL);
  EXPECT_GE(machine.Stats().tlb_hits, 100ULL);
  EXPECT_GT(machine.Stats().TlbHitRate(), 0.90);
}

class ScopedStdinRedirect {
 public:
  ScopedStdinRedirect() : saved_stdin_(::dup(STDIN_FILENO)) {}

  ~ScopedStdinRedirect() {
    if (pipe_write_fd_ >= 0) {
      ::close(pipe_write_fd_);
    }
    if (saved_stdin_ >= 0) {
      ::dup2(saved_stdin_, STDIN_FILENO);
      ::close(saved_stdin_);
    } else {
      ::close(STDIN_FILENO);
    }
  }

  ScopedStdinRedirect(const ScopedStdinRedirect&) = delete;
  ScopedStdinRedirect& operator=(const ScopedStdinRedirect&) = delete;

  void CloseStdin() { ::close(STDIN_FILENO); }

  void CloseWriteEnd() {
    if (pipe_write_fd_ >= 0) {
      ::close(pipe_write_fd_);
      pipe_write_fd_ = -1;
    }
  }

  int WriteEndFd() const noexcept { return pipe_write_fd_; }

  bool RedirectToOpenPipe() {
    int fds[2] = {-1, -1};
    if (::pipe(fds) != 0) {
      return false;
    }
    if (fds[0] != STDIN_FILENO) {
      if (::dup2(fds[0], STDIN_FILENO) < 0) {
        ::close(fds[0]);
        ::close(fds[1]);
        return false;
      }
      ::close(fds[0]);
    }
    pipe_write_fd_ = fds[1];
    return true;
  }

 private:
  int saved_stdin_ = -1;
  int pipe_write_fd_ = -1;
};

TEST(MachineElfTest, ClosedStdinHaltsCleanlyOnWfi) {
  TempElfFile closed_from_start_elf("wfi_closed_stdin");
  {
    std::vector<uint8_t> code;
    PushU32(code, EncodeWfi());
    PushU32(code, EncodeJal(-4, 0));
    WriteRv64Elf(closed_from_start_elf.path, kDramBase, kDramBase, kDramBase, code);
  }

  TempElfFile closed_before_wfi_elf("wfi_closed_stdin_uart");
  {
    std::vector<uint8_t> code;
    PushU32(code, EncodeLui(static_cast<uint32_t>(kUartBase >> 12), 10));
    PushU32(code, EncodeAddi('W', 0, 12));
    PushU32(code, EncodeSb(0, 12, 10));
    PushU32(code, EncodeWfi());
    PushU32(code, EncodeJal(-4, 0));
    WriteRv64Elf(closed_before_wfi_elf.path, kDramBase, kDramBase, kDramBase, code);
  }

  for (const auto mode : SupportedExecModes()) {
    {
      MachineConfig cfg;
      cfg.kernel_path = closed_from_start_elf.path.string();
      cfg.ram_mb = 4;
      cfg.exec_mode = mode;
      cfg.enable_htif = false;
      cfg.enable_stdin = true;

      auto machine_res = Machine::Create(cfg);
      ASSERT_TRUE(machine_res.IsOk()) << machine_res.GetStatus().Message();
      Machine& machine = *machine_res.Value();
      ScopedStdinRedirect stdin_guard;
      stdin_guard.CloseStdin();
      const auto run_res = machine.Run();
      ASSERT_TRUE(run_res.IsOk()) << run_res.GetStatus().Message();
      EXPECT_EQ(run_res.Value(), 0);
      EXPECT_LE(machine.Stats().guest_insns, 16ULL);
    }

    {
      ScopedStdinRedirect stdin_guard;
      ASSERT_TRUE(stdin_guard.RedirectToOpenPipe());
      bool closed = false;

      MachineConfig cfg;
      cfg.kernel_path = closed_before_wfi_elf.path.string();
      cfg.ram_mb = 4;
      cfg.exec_mode = mode;
      cfg.enable_htif = false;
      cfg.enable_stdin = true;
      cfg.uart_tx_callback = [&stdin_guard, &closed](uint8_t b) {
        if (b == 'W' && !closed) {
          closed = true;
          // Close the pipe write end to deliver standard POSIX POLLHUP/EOF to
          // `IoEventLoop` rather than closing fd 0 out from under `poll()`.
          stdin_guard.CloseWriteEnd();
        }
      };

      auto machine_res = Machine::Create(cfg);
      ASSERT_TRUE(machine_res.IsOk()) << machine_res.GetStatus().Message();
      Machine& machine = *machine_res.Value();
      const auto run_res = machine.Run();
      ASSERT_TRUE(run_res.IsOk()) << run_res.GetStatus().Message();
      EXPECT_EQ(run_res.Value(), 0);
      EXPECT_TRUE(closed);
      EXPECT_LE(machine.Stats().guest_insns, 16ULL);
    }
  }
}

TEST(MachineElfTest, DirectUnchainedAtMaxInsnsDoesNotSpeculativelyFaultNextPc) {
  TempElfFile elf_file("direct_unchained_max_insns");
  std::vector<uint8_t> code;
  // Two-instruction TB ending in `jal x0, -8`, targeting unmapped `0x7FFF_FFFC`
  // right when `max_insns = 2` expires (`exec_budget == 0`).
  PushU32(code, EncodeAddi(42, 0, 10));
  PushU32(code, EncodeJal(-8, 0));
  WriteRv64Elf(elf_file.path, kDramBase, kDramBase, kDramBase, code);

  for (const auto mode : SupportedExecModes()) {
    MachineConfig cfg;
    cfg.kernel_path = elf_file.path.string();
    cfg.ram_mb = 4;
    cfg.exec_mode = mode;
    cfg.enable_htif = false;
    cfg.enable_stdin = false;
    cfg.max_insns = 2;

    auto machine_res = Machine::Create(cfg);
    ASSERT_TRUE(machine_res.IsOk()) << machine_res.GetStatus().Message();
    Machine& machine = *machine_res.Value();
    const auto run_res = machine.Run();
    ASSERT_TRUE(run_res.IsOk()) << run_res.GetStatus().Message();
    EXPECT_EQ(run_res.Value(), 0);
    EXPECT_EQ(machine.Stats().guest_insns, 2ULL);
    EXPECT_EQ(machine.Cpu().gpr[10], 42ULL);
    EXPECT_EQ(machine.Cpu().pc, kDramBase - 4ULL);
    EXPECT_EQ(machine.Csrs().Mepc(), 0ULL);
    const auto mcause = machine.Csrs().Read(prism::csr::kMcause, machine.Cpu());
    ASSERT_TRUE(mcause.ok);
    EXPECT_EQ(mcause.value, 0ULL);
  }
}

TEST(MachineElfTest, RejectsInvalidMachineConfigWithoutExceptions) {
  {
    MachineConfig cfg;
    const auto res = Machine::Create(cfg);
    EXPECT_FALSE(res.IsOk());
    EXPECT_EQ(res.GetStatus().Code(), prism::ErrorCode::INVALID_ARGUMENT);
  }
  {
    MachineConfig cfg;
    cfg.kernel_path = "/nonexistent/kernel.elf";
    cfg.ram_mb = 0;
    const auto res = Machine::Create(cfg);
    EXPECT_FALSE(res.IsOk());
    EXPECT_EQ(res.GetStatus().Code(), prism::ErrorCode::INVALID_ARGUMENT);
  }
  {
    MachineConfig cfg;
    cfg.kernel_path = "/nonexistent/kernel.elf";
    cfg.isa_str = "rv32i";
    const auto res = Machine::Create(cfg);
    EXPECT_FALSE(res.IsOk());
    EXPECT_EQ(res.GetStatus().Code(), prism::ErrorCode::INVALID_ARGUMENT);
  }
  {
    // Reserved but unimplemented ISA extension (`V`) must be rejected cleanly
    // at machine creation rather than silently advertised in `misa`/DTB.
    for (const char* isa : {"rv64gcv", "rv64gcv_zbb"}) {
      MachineConfig cfg;
      cfg.kernel_path = "/nonexistent/kernel.elf";
      cfg.isa_str = isa;
      const auto res = Machine::Create(cfg);
      EXPECT_FALSE(res.IsOk()) << "Expected rejection for unimplemented ISA: " << isa;
      EXPECT_EQ(res.GetStatus().Code(), prism::ErrorCode::INVALID_ARGUMENT);
    }
  }
  {
    MachineConfig cfg;
    cfg.kernel_path = "/nonexistent/kernel.elf";
    const auto res = Machine::Create(cfg);
    EXPECT_FALSE(res.IsOk());
    EXPECT_EQ(res.GetStatus().Code(), prism::ErrorCode::IO_ERROR);
  }
}

TEST(MachineElfTest, DefaultIsaRv64gcExecutesFpAndDynamicFrmAndFsTbCacheInvalidation) {
  // End-to-end `Machine` verification (both `IR_INTERP` and `JIT`) covering:
  //   1. Default `--isa` == `rv64gc_zicntr_sstc`.
  //   2. Dynamic `frm` TB-cache round-trip at `loop_head` (`0x28`):
  //      `frm=0` (succeeds, `s0: 0->1`) -> `frm=5` (traps `IllegalInstruction`,
  //      `s1: 0->1`, handler restores `frm=0` and `mret`s to `loop_head`) ->
  //      `frm=0` resumes cleanly without hitting a stale trap TB (`s0: 1->2`).
  //   3. `mstatus.FS` TB-cache round-trip at `fs_probe` (`0x50`):
  //      `Dirty -> Off` (traps `IllegalInstruction`, `s1: 1->2`, handler sets
  //      `FS=Clean` and `mret`s to `fs_probe`) -> `Clean -> Dirty` succeeds!
  auto encode_r = [](uint32_t funct7, RegIdx rs2, RegIdx rs1, uint32_t funct3, RegIdx rd,
                     uint32_t opcode) -> uint32_t {
    return ((funct7 & 0x7FU) << 25) | (uint32_t{rs2 & 0x1FU} << 20) |
           (uint32_t{rs1 & 0x1FU} << 15) | ((funct3 & 0x7U) << 12) | (uint32_t{rd & 0x1FU} << 7) |
           (opcode & 0x7FU);
  };

  TempElfFile elf_file("rv64gc_fp_frm_fs_cache");
  std::vector<uint8_t> code;

  // 0x00: `mtvec = kDramBase + 0x80` (`auipc t0, 0; addi t0, t0, 0x80; csrw mtvec, t0`).
  PushU32(code, EncodeU(0U, 5, 0x17U));
  PushU32(code, EncodeAddi(0x80, 5, 5));
  PushU32(code, EncodeCsrrw(0, prism::csr::kMtvec, 5));
  // 0x0C: enable `mstatus.FS = Initial` (`0x2000`).
  PushU32(code, EncodeLui(2U, 5));
  PushU32(code, EncodeCsrrs(0, prism::csr::kMstatus, 5));
  // 0x14: `t1 = 3`, `t2 = 2`, `s0 = 0` (loop_head success count), `s1 = 0` (trap count).
  PushU32(code, EncodeAddi(3, 0, 6));
  PushU32(code, EncodeAddi(2, 0, 7));
  PushU32(code, EncodeAddi(0, 0, 8));
  PushU32(code, EncodeAddi(0, 0, 9));
  // 0x24: `f0 = 3.0`, `f1 = 2.0`.
  PushU32(code, encode_r(0x69U, 0, 6, 0U, 0, 0x53U));  // fcvt.d.w f0, t1
  PushU32(code, encode_r(0x69U, 0, 7, 0U, 1, 0x53U));  // fcvt.d.w f1, t2

  // 0x2C (`loop_head`): `fadd.d f2, f0, f1` (rm = 7 = DYN) + `fcvt.w.d a0, f2`.
  const size_t loop_head = code.size();
  PushU32(code, encode_r(0x01U, 1, 0, 7U, 2, 0x53U));   // fadd.d   f2, f0, f1 (DYN)
  PushU32(code, encode_r(0x61U, 0, 2, 0U, 10, 0x53U));  // fcvt.w.d a0, f2 -> 5
  PushU32(code, EncodeAddi(1, 8, 8));                   // s0 += 1
  // If `s0 == 2` (resumed cleanly after `frm=5->0` `mret`), skip to `fs_test`.
  PushU32(code, EncodeAddi(2, 0, 14));  // a4 = 2
  PushU32(code, EncodeBeq(12, 14, 8));  // beq s0, a4, +12 -> fs_test
  // First pass (`s0 == 1`): write reserved `frm = 5` and jump back to `loop_head`.
  PushU32(code, EncodeI(static_cast<int32_t>(prism::csr::kFrm), 5, 5U, 0, 0x73U));
  PushU32(code, EncodeJal(static_cast<int32_t>(loop_head) - static_cast<int32_t>(code.size()), 0));

  // `fs_test`: clear `mstatus.FS` (`Dirty -> Off` via `csrrc mstatus, 0x6000`).
  PushU32(code, EncodeLui(6U, 5));  // t0 = 0x6000
  PushU32(code, EncodeI(static_cast<int32_t>(prism::csr::kMstatus), 5, 3U, 0, 0x73U));  // csrrc
  // `fs_probe`: traps while `FS == Off`; handler sets `FS = Clean` and `mret`s here,
  // after which `fadd.d` succeeds and transitions `FS -> Dirty`.
  PushU32(code, encode_r(0x01U, 1, 0, 0U, 3, 0x53U));   // fadd.d   f3, f0, f1 (RNE)
  PushU32(code, encode_r(0x61U, 0, 3, 0U, 15, 0x53U));  // fcvt.w.d a5, f3 -> 5
  // Signal `tohost = 1` and halt.
  PushU32(code, EncodeLui(0x80001U, 12));
  PushU32(code, EncodeSlli(32, 12, 12));
  PushU32(code, EncodeSrli(32, 12, 12));
  PushU32(code, EncodeAddi(1, 0, 13));
  PushU32(code, EncodeSd(0, 13, 12));
  PushU32(code, EncodeJal(0, 0));

  ASSERT_LE(code.size(), 0x80U);
  while (code.size() < 0x80U) {
    PushU32(code, EncodeAddi(0, 0, 0));
  }

  // 0x80 (`trap_handler`): records `mcause` in `a1`, increments `s1`:
  //   - Trap #1 (`s1 == 1`): restore `frm = 0` and `mret` back to `loop_head`.
  //   - Trap #2 (`s1 == 2`): set `mstatus.FS = Clean` (`0x4000`) and `mret` back to `fs_probe`.
  PushU32(code, EncodeCsrrs(11, prism::csr::kMcause, 0));
  PushU32(code, EncodeAddi(1, 9, 9));   // s1 += 1
  PushU32(code, EncodeAddi(1, 0, 14));
  PushU32(code, EncodeBeq(16, 14, 9));  // if s1 == 1 -> restore_frm
  // Trap #2: set `mstatus.FS = Clean` (`0x4000`) and `mret`.
  PushU32(code, EncodeLui(4U, 5));
  PushU32(code, EncodeCsrrs(0, prism::csr::kMstatus, 5));
  PushU32(code, EncodeMret());
  // Trap #1 (`restore_frm`): restore `frm = 0` and `mret`.
  PushU32(code, EncodeI(static_cast<int32_t>(prism::csr::kFrm), 0, 5U, 0, 0x73U));
  PushU32(code, EncodeMret());

  WriteRv64Elf(elf_file.path, kDramBase, kDramBase, kTohostAddr, code);

  for (const auto mode : SupportedExecModes()) {
    MachineConfig cfg;
    cfg.kernel_path = elf_file.path.string();
    cfg.ram_mb = 4;
    cfg.exec_mode = mode;
    cfg.enable_htif = true;
    cfg.enable_stdin = false;
    cfg.max_insns = 10000;

    EXPECT_EQ(cfg.isa_str,
              "rv64gc_zba_zbb_zbc_zbs_zicond_zicboz_zicbom_zicntr_sstc_svnapot_svpbmt");
    auto machine_res = Machine::Create(cfg);
    ASSERT_TRUE(machine_res.IsOk()) << machine_res.GetStatus().Message();
    Machine& machine = *machine_res.Value();
    const auto run_res = machine.Run();
    ASSERT_TRUE(run_res.IsOk()) << run_res.GetStatus().Message();
    EXPECT_EQ(run_res.Value(), 0);
    EXPECT_EQ(machine.Cpu().gpr[10], 5ULL);  // `a0`: result of `loop_head` after `mret`
    EXPECT_EQ(machine.Cpu().gpr[15], 5ULL);  // `a5`: result of `fs_probe` after `Clean->Dirty`
    EXPECT_EQ(machine.Cpu().gpr[8], 2ULL);   // `s0`: `loop_head` succeeded before & after trap
    EXPECT_EQ(machine.Cpu().gpr[9], 2ULL);   // `s1`: exact 2 traps (`frm=5` and `FS=Off`)
    EXPECT_EQ(machine.Cpu().gpr[11],
              static_cast<uint64_t>(prism::ExceptionCode::ILLEGAL_INSTRUCTION));
    EXPECT_EQ(machine.Csrs().FsState(), 2U);
    EXPECT_NE(machine.Csrs().Mstatus() & prism::csr::kMstatusSd, 0ULL);
  }
}

TEST(MachineElfTest, Rv64imacIsaStrictlyTrapsFpInstructionsEndToEnd) {
  TempElfFile elf_file("rv64imac_traps_fp");
  std::vector<uint8_t> code;

  // 0x00: `mtvec = kDramBase + 0x40`, then execute `flw f0, 0(x0)` which MUST trap
  // `IllegalInstruction` under `--isa rv64imac_zicsr_zifencei_zicntr_sstc`.
  PushU32(code, EncodeU(0U, 5, 0x17U));
  PushU32(code, EncodeAddi(0x40, 5, 5));
  PushU32(code, EncodeCsrrw(0, prism::csr::kMtvec, 5));
  PushU32(code, EncodeI(0, 0, 2U, 0, 0x07U));  // flw f0, 0(x0) -> IllegalInstruction
  PushU32(code, EncodeJal(0, 0));

  while (code.size() < 0x40U) {
    PushU32(code, EncodeAddi(0, 0, 0));
  }
  // 0x40 (`trap_handler`): capture `mcause` in `a0`, write `tohost = 1`, spin.
  PushU32(code, EncodeCsrrs(10, prism::csr::kMcause, 0));
  PushU32(code, EncodeLui(0x80001U, 12));
  PushU32(code, EncodeSlli(32, 12, 12));
  PushU32(code, EncodeSrli(32, 12, 12));
  PushU32(code, EncodeAddi(1, 0, 13));
  PushU32(code, EncodeSd(0, 13, 12));
  PushU32(code, EncodeJal(0, 0));

  WriteRv64Elf(elf_file.path, kDramBase, kDramBase, kTohostAddr, code);

  for (const auto mode : SupportedExecModes()) {
    MachineConfig cfg;
    cfg.kernel_path = elf_file.path.string();
    cfg.isa_str = "rv64imac_zicsr_zifencei_zicntr_sstc";
    cfg.ram_mb = 4;
    cfg.exec_mode = mode;
    cfg.enable_htif = true;
    cfg.enable_stdin = false;
    cfg.max_insns = 10000;

    auto machine_res = Machine::Create(cfg);
    ASSERT_TRUE(machine_res.IsOk()) << machine_res.GetStatus().Message();
    Machine& machine = *machine_res.Value();
    const auto run_res = machine.Run();
    ASSERT_TRUE(run_res.IsOk()) << run_res.GetStatus().Message();
    EXPECT_EQ(run_res.Value(), 0);
    EXPECT_EQ(machine.Cpu().gpr[10],
              static_cast<uint64_t>(prism::ExceptionCode::ILLEGAL_INSTRUCTION));
  }
}

TEST(MachineElfTest, SingleHartWfiWakesImmediatelyOnAsyncUartIrq) {
  TempElfFile elf_file("single_hart_async_uart_wfi");
  std::vector<uint8_t> code;

  // Configure PLIC context 0 (M-mode) to accept UART IRQ 10:
  //   *(uint32_t*)(0x0C00'0000 + 10*4) = 1     (priority[10] = 1)
  //   *(uint32_t*)(0x0C00'2000)        = 1<<10 (enable ctx 0 IRQ 10)
  //   *(uint32_t*)(0x0C20'0000)        = 0     (threshold ctx 0 = 0)
  PushU32(code, EncodeLui(0x0C000U, 5));
  PushU32(code, EncodeAddi(1, 0, 6));
  PushU32(code, EncodeSw(40, 6, 5));
  PushU32(code, EncodeLui(0x0C002U, 5));
  PushU32(code, EncodeAddi(1024, 0, 6));
  PushU32(code, EncodeSw(0, 6, 5));
  PushU32(code, EncodeLui(0x0C200U, 5));
  PushU32(code, EncodeSw(0, 0, 5));

  // Enable UART RX IRQ (`IER = 1`) and transmit `'R'` so the test thread knows
  // the guest is armed and about to park in `WFI`.
  PushU32(code, EncodeLui(static_cast<uint32_t>(kUartBase >> 12), 7));
  PushU32(code, EncodeAddi(1, 0, 6));
  PushU32(code, EncodeSb(1, 6, 7));  // UART IER = RX_ENABLE
  PushU32(code, EncodeAddi('R', 0, 6));
  PushU32(code, EncodeSb(0, 6, 7));  // UART THR = 'R'

  // Enable `mie.MEIE` (`1 << 11 = 2048`) with `mstatus.MIE = 0` so `WFI` wakes
  // locally on PLIC IRQ 10 without needing a trap handler, then read RBR into `a0`
  // and trigger clean poweroff via SiFive Test (`0x0010_0000 = 0x5555`).
  PushU32(code, EncodeLui(1U, 6));
  PushU32(code, EncodeSrli(1, 6, 6));  // x6 = 2048 (`MEIE`)
  PushU32(code, EncodeCsrrw(0, prism::csr::kMie, 6));
  PushU32(code, EncodeWfi());
  PushU32(code, EncodeI(0, 7, 4U, 10, 0x03U));  // lbu a0, 0(x7) (UART RBR)

  PushU32(code, EncodeLui(0x00100U, 8));        // SiFive Test base (`0x100000`)
  PushU32(code, EncodeLui(0x5U, 9));            // 0x5000
  PushU32(code, EncodeAddi(0x555, 9, 9));       // 0x5555 (`kSifiveFinisherPass`)
  PushU32(code, EncodeSw(0, 9, 8));
  PushU32(code, EncodeJal(0, 0));

  WriteRv64Elf(elf_file.path, kDramBase, kDramBase, kDramBase, code);

  for (const auto mode : SupportedExecModes()) {
    ScopedStdinRedirect stdin_guard;
    ASSERT_TRUE(stdin_guard.RedirectToOpenPipe());
    const int write_fd = stdin_guard.WriteEndFd();
    ASSERT_GE(write_fd, 0);

    std::atomic<bool> sender_started{false};
    std::thread sender;

    MachineConfig cfg;
    cfg.kernel_path = elf_file.path.string();
    cfg.ram_mb = 4;
    cfg.exec_mode = mode;
    cfg.enable_htif = false;
    cfg.enable_stdin = true;
    cfg.uart_tx_callback = [&](uint8_t b) {
      if (b == 'R' && !sender_started.exchange(true, std::memory_order_acq_rel)) {
        sender = std::thread([write_fd]() {
          std::this_thread::sleep_for(std::chrono::milliseconds(15));
          const char ch = 'Q';
          const ssize_t written = ::write(write_fd, &ch, 1);
          (void)written;
        });
      }
    };

    auto machine_res = Machine::Create(cfg);
    ASSERT_TRUE(machine_res.IsOk()) << machine_res.GetStatus().Message();
    Machine& machine = *machine_res.Value();

    const auto t0 = std::chrono::steady_clock::now();
    const auto run_res = machine.Run();
    const auto elapsed_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0)
            .count();
    if (sender.joinable()) {
      sender.join();
    }

    ASSERT_TRUE(run_res.IsOk()) << run_res.GetStatus().Message();
    EXPECT_EQ(run_res.Value(), 0);
    EXPECT_TRUE(sender_started.load(std::memory_order_acquire));
    EXPECT_EQ(machine.Cpu().gpr[10], static_cast<uint64_t>('Q'));
    EXPECT_LT(elapsed_ms, 500);
  }
}

TEST(MachineElfTest, WarmRebootReloadsGuestAndRespectsNoRebootAndMaxInsns) {
  TempElfFile elf_file("warm_reboot");

  // Bare-metal RV64 program at `0x8000_0000`:
  //   1. Assert `mscratch == 0` and DRAM scratch word at `0x8001_0000` == 0
  //      (verifying CSR and DRAM reset on every warm reboot); fail with code 1
  //      on `SifiveTest` if any stale state survived.
  //   2. Dirty both `mscratch` (`0x5A`) and DRAM scratch (`0x5A`).
  //   3. Transmit `'B'` on UART0 (`0x1000_0000`). The host test callback counts
  //      boots and pushes `'S'` into UART RX on the target boot.
  //   4. Read UART LSR (`0x1000_0005`) bit 0 (`DR`):
  //        - `DR == 0`: write `0x7777` (`kSifiveFinisherReset`) to `0x0010_0000`
  //        - `DR == 1`: write `0x5555` (`kSifiveFinisherPass`)  to `0x0010_0000`
  constexpr Addr kScratchAddr = kDramBase + 0x10000ULL;
  auto patch_u32 = [](std::vector<uint8_t>& buf, size_t offset, uint32_t v) {
    buf[offset + 0] = static_cast<uint8_t>(v & 0xFFU);
    buf[offset + 1] = static_cast<uint8_t>((v >> 8) & 0xFFU);
    buf[offset + 2] = static_cast<uint8_t>((v >> 16) & 0xFFU);
    buf[offset + 3] = static_cast<uint8_t>((v >> 24) & 0xFFU);
  };

  std::vector<uint8_t> code;
  // Check `mscratch == 0`.
  PushU32(code, EncodeCsrrs(5, prism::csr::kMscratch, 0));
  const size_t bne_csr_fail_pos = code.size();
  PushU32(code, 0U);  // Placeholder: `bne x5, x0, fail`

  // Check DRAM[0x8001_0000] == 0.
  EmitLoadU32Addr(code, 6, static_cast<uint32_t>(kScratchAddr));
  PushU32(code, EncodeLw(0, 6, 5));
  const size_t bne_dram_fail_pos = code.size();
  PushU32(code, 0U);  // Placeholder: `bne x5, x0, fail`

  // Dirty both `mscratch` and DRAM[0x8001_0000] before rebooting.
  PushU32(code, EncodeAddi(0x5A, 0, 5));
  PushU32(code, EncodeCsrrw(0, prism::csr::kMscratch, 5));
  PushU32(code, EncodeSw(0, 5, 6));

  // Emit boot marker `'B'` to UART0 THR and poll LSR.DR (`0x1000_0005` bit 0).
  PushU32(code, EncodeLui(static_cast<uint32_t>(kUartBase >> 12), 7));
  PushU32(code, EncodeAddi('B', 0, 5));
  PushU32(code, EncodeSb(0, 5, 7));
  PushU32(code, EncodeLbu(5, 7, 5));           // x5 = UART LSR
  PushU32(code, EncodeI(1, 5, 7U, 5, 0x13U));  // andi x5, x5, 1 (`LSR.DR`)

  // Prepare SiFive Test base (`0x0010_0000`).
  PushU32(code, EncodeLui(0x00100U, 8));
  const size_t bne_pass_pos = code.size();
  PushU32(code, 0U);  // Placeholder: `bne x5, x0, do_pass`

  // Warm reboot path: write `0x7777` (`kSifiveFinisherReset`).
  PushU32(code, EncodeLui(0x7U, 9));
  PushU32(code, EncodeAddi(0x777, 9, 9));
  PushU32(code, EncodeSw(0, 9, 8));
  PushU32(code, EncodeJal(0, 0));

  // Clean poweroff path (`do_pass`): write `0x5555` (`kSifiveFinisherPass`).
  const size_t pass_label = code.size();
  PushU32(code, EncodeLui(0x5U, 9));
  PushU32(code, EncodeAddi(0x555, 9, 9));
  PushU32(code, EncodeSw(0, 9, 8));
  PushU32(code, EncodeJal(0, 0));

  // Failure path (`fail`): write `(1 << 16) | 0x3333` (`kSifiveFinisherFail`).
  const size_t fail_label = code.size();
  PushU32(code, EncodeLui(0x13U, 9));
  PushU32(code, EncodeAddi(0x333, 9, 9));
  PushU32(code, EncodeSw(0, 9, 8));
  PushU32(code, EncodeJal(0, 0));

  patch_u32(code, bne_csr_fail_pos,
            EncodeB(static_cast<int32_t>(fail_label - bne_csr_fail_pos), 0, 5, 1U, 0x63U));
  patch_u32(code, bne_dram_fail_pos,
            EncodeB(static_cast<int32_t>(fail_label - bne_dram_fail_pos), 0, 5, 1U, 0x63U));
  patch_u32(code, bne_pass_pos,
            EncodeB(static_cast<int32_t>(pass_label - bne_pass_pos), 0, 5, 1U, 0x63U));

  WriteRv64Elf(elf_file.path, kDramBase, kDramBase, kDramBase, code);

  for (const auto mode : SupportedExecModes()) {
    // 1. Default warm reboot: boots twice with clean DRAM & CSRs, then powers off cleanly.
    {
      std::string tx_log;
      Machine* raw_machine = nullptr;

      MachineConfig cfg;
      cfg.kernel_path = elf_file.path.string();
      cfg.ram_mb = 4;
      cfg.exec_mode = mode;
      cfg.enable_stdin = false;
      cfg.no_reboot = false;
      cfg.uart_tx_callback = [&](uint8_t b) {
        tx_log.push_back(static_cast<char>(b));
        if (tx_log.size() == 2U && raw_machine != nullptr) {
          raw_machine->Uart().PushRxByte('S');
        }
      };

      auto machine_res = Machine::Create(cfg);
      ASSERT_TRUE(machine_res.IsOk()) << machine_res.GetStatus().Message();
      raw_machine = machine_res.Value().get();

      const auto rc = raw_machine->Run();
      ASSERT_TRUE(rc.IsOk()) << rc.GetStatus().Message();
      EXPECT_EQ(rc.Value(), 0);
      EXPECT_EQ(tx_log, "BB");
      EXPECT_GT(raw_machine->Stats().guest_insns, 20ULL);
    }

    // 2. `--no-reboot`: exits cleanly with code 0 on the very first `0x7777` write.
    {
      std::string tx_log;
      MachineConfig cfg;
      cfg.kernel_path = elf_file.path.string();
      cfg.ram_mb = 4;
      cfg.exec_mode = mode;
      cfg.enable_stdin = false;
      cfg.no_reboot = true;
      cfg.uart_tx_callback = [&](uint8_t b) { tx_log.push_back(static_cast<char>(b)); };

      auto machine_res = Machine::Create(cfg);
      ASSERT_TRUE(machine_res.IsOk()) << machine_res.GetStatus().Message();
      const auto rc = machine_res.Value()->Run();
      ASSERT_TRUE(rc.IsOk()) << rc.GetStatus().Message();
      EXPECT_EQ(rc.Value(), 0);
      EXPECT_EQ(tx_log, "B");
    }

    // 3. Infinite reboot loop terminates cleanly under `--max-insns`.
    {
      std::string tx_log;
      MachineConfig cfg;
      cfg.kernel_path = elf_file.path.string();
      cfg.ram_mb = 4;
      cfg.exec_mode = mode;
      cfg.enable_stdin = false;
      cfg.no_reboot = false;
      cfg.max_insns = 200ULL;
      cfg.uart_tx_callback = [&](uint8_t b) { tx_log.push_back(static_cast<char>(b)); };

      auto machine_res = Machine::Create(cfg);
      ASSERT_TRUE(machine_res.IsOk()) << machine_res.GetStatus().Message();
      const auto rc = machine_res.Value()->Run();
      ASSERT_TRUE(rc.IsOk()) << rc.GetStatus().Message();
      EXPECT_EQ(rc.Value(), 0);
      EXPECT_GE(tx_log.size(), 2U);
      EXPECT_GE(machine_res.Value()->Stats().guest_insns, 200ULL);
    }
  }
}

TEST(MachineElfTest, PmpSubPageExecAndMidPageCsrwRevocationInIrInterpAndJit) {
  // End-to-end test exercising both `JitExecutionEngine` and `SharedJitExecutionEngine`
  // sub-page PMP execute fallback + `csrw pmpcfg0` immediate next-PC revocation:
  //   1. S-mode warms up a SAME_PAGE branch (`0x8000'2000 -> 0x8000'2010`) across
  //      4 loop iterations while PMP Entry 0 grants full 4 KiB NAPOT `R|X` on `0x8000'2000`.
  //   2. S-mode `ecall`s to M-mode, which narrows Entry 0 to a sub-page 16-byte NAPOT
  //      `[0x8000'2000 .. 0x8000'200F]` (revoking `X` at `0x8000'2010` on the SAME page!)
  //      and `mret`s back to `0x8000'2000`.
  //   3. Reaching `0x8000'2010` MUST trap (`INSTRUCTION_ACCESS_FAULT`, `mtval == 0x8000'2010`)
  //      instead of following the previously warmed SAME_PAGE direct chain.
  //   4. M-mode jumps to `0x8000'3000`, where `csrw pmpcfg0, t0` locks NA4 `[0x8000'3004..+3]`
  //      with `L=1, RWX=0`; the very next instruction at `0x8000'3004` MUST immediately trap
  //      (`INSTRUCTION_ACCESS_FAULT`, `mtval == 0x8000'3004`) without executing.
  constexpr Addr kTrapHandlerAddr = kDramBase + 0x0400ULL;
  constexpr Addr kSubPageAddr = kDramBase + 0x2000ULL;
  constexpr Addr kSubPageTarget = kDramBase + 0x2010ULL;
  constexpr Addr kSelfLockAddr = kDramBase + 0x3000ULL;
  constexpr Addr kSelfLockVictim = kDramBase + 0x3004ULL;

  std::vector<uint8_t> image(0x3100U, 0U);
  auto write_at = [&](Addr addr, const std::vector<uint8_t>& bytes) {
    const size_t off = static_cast<size_t>(addr - kDramBase);
    ASSERT_LE(off + bytes.size(), image.size());
    std::memcpy(image.data() + off, bytes.data(), bytes.size());
  };

  // --- M-mode startup at `kDramBase` (`0x8000'0000`) ---
  std::vector<uint8_t> boot;
  // Set `mtvec = kTrapHandlerAddr`.
  EmitLoadU32Addr(boot, 5, static_cast<uint32_t>(kTrapHandlerAddr));  // t0
  PushU32(boot, EncodeCsrrw(0, prism::csr::kMtvec, 5));
  // Configure Entry 0 = 4 KiB NAPOT `0x8000'2000..0x8000'2FFF` (`R|X`).
  EmitLoadU32Addr(boot, 5, static_cast<uint32_t>((kSubPageAddr >> 2) | 0x1FFULL));
  PushU32(boot, EncodeCsrrw(0, prism::csr::kPmpaddr0, 5));
  PushU32(boot, EncodeAddi(static_cast<int32_t>(prism::csr::kPmpModeNapot | prism::csr::kPmpR |
                                                prism::csr::kPmpX),
                           0, 5));
  PushU32(boot, EncodeCsrrw(0, prism::csr::kPmpcfg0, 5));
  // `s0(x8) = 0` (loop iterations at `0x8000'2000`), `s1(x9) = 0` (hits at `0x8000'2010`),
  // `a2(x12) = 0` (trap stage counter).
  PushU32(boot, EncodeAddi(0, 0, 8));
  PushU32(boot, EncodeAddi(0, 0, 9));
  PushU32(boot, EncodeAddi(0, 0, 12));
  // Prepare `mstatus.MPP = Supervisor (1 << 11)` and `mepc = kSubPageAddr`, then `mret`.
  PushU32(boot, EncodeLui(0x1U, 5));    // t0 = 0x1000
  PushU32(boot, EncodeSrli(1U, 5, 5));  // t0 = 0x800 (`MPP = S`)
  PushU32(boot, EncodeCsrrw(0, prism::csr::kMstatus, 5));
  EmitLoadU32Addr(boot, 5, static_cast<uint32_t>(kSubPageAddr));
  PushU32(boot, EncodeCsrrw(0, prism::csr::kMepc, 5));
  PushU32(boot, EncodeMret());
  write_at(kDramBase, boot);

  // --- S-mode code at `kSubPageAddr` (`0x8000'2000`) ---
  // `0x8000'2000`: addi s0, s0, 1
  // `0x8000'2004`: jal x0, +12  (jumps to `0x8000'2010` on SAME 4 KiB page)
  std::vector<uint8_t> sub_lo;
  PushU32(sub_lo, EncodeAddi(1, 8, 8));
  PushU32(sub_lo, EncodeJal(12, 0));
  write_at(kSubPageAddr, sub_lo);

  // `0x8000'2010`: addi s1, s1, 1; addi t0, x0, 4; beq s1, t0, +8; jal x0, -28 (`0x8000'2000`);
  // ecall
  std::vector<uint8_t> sub_hi;
  PushU32(sub_hi, EncodeAddi(1, 9, 9));  // +0x00: s1++
  PushU32(sub_hi, EncodeAddi(4, 0, 5));  // +0x04: t0 = 4
  PushU32(sub_hi, EncodeBeq(8, 5, 9));   // +0x08: if s1 == 4 -> +0x10 (ecall)
  PushU32(sub_hi, EncodeJal(-28, 0));    // +0x0C: loop back to `0x8000'2000` (warms SAME_PAGE)
  PushU32(sub_hi, 0x0000'0073U);         // +0x10: ecall
  write_at(kSubPageTarget, sub_hi);

  // --- M-mode self-locking test at `kSelfLockAddr` (`0x8000'3000`) ---
  // `0x8000'3000`: csrw pmpcfg0, t0 (locks NA4 `[0x8000'3004..+3]` with `L=1, RWX=0`)
  // `0x8000'3004`: addi s4(x20), x0, 99 (MUST NOT execute!)
  std::vector<uint8_t> self_lock;
  PushU32(self_lock, EncodeCsrrw(0, prism::csr::kPmpcfg0, 5));
  PushU32(self_lock, EncodeAddi(99, 0, 20));
  write_at(kSelfLockAddr, self_lock);

  // --- M-mode trap handler at `kTrapHandlerAddr` (`0x8000'0400`) ---
  // Stage 0 (S-mode ecall): narrow Entry 0 to 16B NAPOT `[0x8000'2000..0x8000'200F]` (`| 0x1`)
  //                         and `mret` back to `0x8000'2000`.
  // Stage 1 (sub-page X fault): capture `mcause->s2(x18)`, `mtval->s3(x19)`, set up Entry 1
  //                             NA4 `kSelfLockVictim`, load `t0` with Entry 1 `L|NA4`, jump to
  //                             `kSelfLockAddr`.
  // Stage 2 (self-lock X fault): capture `mcause->s5(x21)`, `mtval->s6(x22)`, write HTIF `tohost =
  // 1`.
  std::vector<uint8_t> trap;
  // Branch on `a2(x12)`: 0 -> stage0, 1 -> stage1, else -> stage2.
  const size_t b_stage1_idx = trap.size();
  PushU32(trap, 0U);  // placeholder `addi t1, x0, 1; beq a2, t1, stage1`
  PushU32(trap, 0U);
  const size_t b_stage2_idx = trap.size();
  PushU32(trap, 0U);  // placeholder `addi t1, x0, 2; beq a2, t1, stage2`
  PushU32(trap, 0U);

  // Stage 0:
  PushU32(trap, EncodeAddi(1, 0, 12));                                   // a2 = 1
  EmitLoadU32Addr(trap, 5,
                  static_cast<uint32_t>((kSubPageAddr >> 2) | 0x1ULL));  // tz=1 -> 16B NAPOT
  PushU32(trap, EncodeCsrrw(0, prism::csr::kPmpaddr0, 5));
  EmitLoadU32Addr(trap, 5, static_cast<uint32_t>(kSubPageAddr));
  PushU32(trap, EncodeCsrrw(0, prism::csr::kMepc, 5));
  PushU32(trap, EncodeMret());

  // Stage 1:
  const size_t stage1_off = trap.size();
  PushU32(trap, EncodeAddi(2, 0, 12));                     // a2 = 2
  PushU32(trap, EncodeCsrrs(18, prism::csr::kMcause, 0));  // s2 = mcause
  PushU32(trap, EncodeCsrrs(19, prism::csr::kMtval, 0));   // s3 = mtval
  // Set `pmpaddr1 = kSelfLockVictim >> 2`, and prepare `t0 = (L | NA4) << 8 | Entry0_cfg`.
  EmitLoadU32Addr(trap, 6, static_cast<uint32_t>(kSelfLockVictim >> 2));
  PushU32(trap, EncodeCsrrw(0, static_cast<uint16_t>(prism::csr::kPmpaddr0 + 1U), 6));
  const uint32_t lock_cfg =
      static_cast<uint32_t>(prism::csr::kPmpModeNapot | prism::csr::kPmpR | prism::csr::kPmpX) |
      (static_cast<uint32_t>(prism::csr::kPmpL | prism::csr::kPmpModeNa4) << 8);
  EmitLoadU32Addr(trap, 5, lock_cfg);  // t0 = lock_cfg
  EmitLoadU32Addr(trap, 6, static_cast<uint32_t>(kSelfLockAddr));
  PushU32(trap, EncodeJalr(0, 6, 0));  // jr t1 -> `0x8000'3000`

  // Stage 2:
  const size_t stage2_off = trap.size();
  PushU32(trap, EncodeCsrrs(21, prism::csr::kMcause, 0));  // s5 = mcause
  PushU32(trap, EncodeCsrrs(22, prism::csr::kMtval, 0));   // s6 = mtval
  EmitLoadU32Addr(trap, 5, static_cast<uint32_t>(kTohostAddr));
  PushU32(trap, EncodeAddi(1, 0, 6));
  PushU32(trap, EncodeSd(0, 6, 5));  // *tohost = 1 (pass)
  PushU32(trap, EncodeJal(0, 0));    // halt spin

  // Patch stage dispatch branches.
  auto patch_u32 = [&](size_t off, uint32_t inst) {
    std::memcpy(trap.data() + off, &inst, sizeof(inst));
  };
  patch_u32(b_stage1_idx, EncodeAddi(1, 0, 6));
  patch_u32(b_stage1_idx + 4U,
            EncodeBeq(static_cast<int32_t>(stage1_off - (b_stage1_idx + 4U)), 6, 12));
  patch_u32(b_stage2_idx, EncodeAddi(2, 0, 6));
  patch_u32(b_stage2_idx + 4U,
            EncodeBeq(static_cast<int32_t>(stage2_off - (b_stage2_idx + 4U)), 6, 12));
  write_at(kTrapHandlerAddr, trap);

  TempElfFile elf_file("pmp_subpage_exec");
  WriteRv64Elf(elf_file.path, kDramBase, kDramBase, kTohostAddr, image);

  for (const auto mode : SupportedExecModes()) {
    MachineConfig cfg;
    cfg.kernel_path = elf_file.path.string();
    cfg.ram_mb = 4;
    cfg.exec_mode = mode;
    cfg.enable_htif = true;
    cfg.enable_stdin = false;
    cfg.max_insns = 10000;

    auto machine_res = Machine::Create(cfg);
    ASSERT_TRUE(machine_res.IsOk()) << machine_res.GetStatus().Message();
    Machine& machine = *machine_res.Value();
    const auto run_res = machine.Run();
    ASSERT_TRUE(run_res.IsOk()) << run_res.GetStatus().Message();
    EXPECT_EQ(run_res.Value(), 0);

    // `0x8000'2000` executed 4 times during warmup + 1 time after narrowing Entry 0 == 5.
    // `0x8000'2010` executed 4 times during warmup and 0 times after narrowing == 4.
    EXPECT_EQ(machine.Cpu().gpr[8], 5ULL);
    EXPECT_EQ(machine.Cpu().gpr[9], 4ULL);
    EXPECT_EQ(machine.Cpu().gpr[18],
              static_cast<uint64_t>(prism::ExceptionCode::INSTRUCTION_ACCESS_FAULT));
    EXPECT_EQ(machine.Cpu().gpr[19], kSubPageTarget);

    // Mid-page `csrw pmpcfg0` at `0x8000'3000` immediately blocked `0x8000'3004`.
    EXPECT_EQ(machine.Cpu().gpr[20], 0ULL);
    EXPECT_EQ(machine.Cpu().gpr[21],
              static_cast<uint64_t>(prism::ExceptionCode::INSTRUCTION_ACCESS_FAULT));
    EXPECT_EQ(machine.Cpu().gpr[22], kSelfLockVictim);
  }
}

TEST(MachineElfTest, SdtrigExecLoadStoreAmoCboZeroAndMedelegInIrAndJit) {
  constexpr uint64_t kTohostAddr = kDramBase + 0x1000ULL;
  constexpr uint64_t kExecPage = kDramBase + 0x2000ULL;
  constexpr uint64_t kDataPage = kDramBase + 0x3000ULL;
  constexpr uint64_t kMTrapAddr = kDramBase + 0x4000ULL;
  constexpr uint64_t kSTrapAddr = kDramBase + 0x5000ULL;
  constexpr uint64_t kSCodeAddr = kDramBase + 0x6000ULL;

  auto encode_or = [](RegIdx rs2, RegIdx rs1, RegIdx rd) -> uint32_t {
    return (uint32_t{rs2 & 0x1FU} << 20) | (uint32_t{rs1 & 0x1FU} << 15) | (6U << 12) |
           (uint32_t{rd & 0x1FU} << 7) | 0x33U;
  };
  auto encode_ld = [](int32_t imm12, RegIdx rs1, RegIdx rd) -> uint32_t {
    return EncodeI(imm12, rs1, 3U, rd, 0x03U);
  };
  auto encode_cbo_zero = [](RegIdx rs1) -> uint32_t {
    return (0x004U << 20) | (uint32_t{rs1 & 0x1FU} << 15) | (2U << 12) | 0x0FU;
  };
  auto encode_amoadd_d = [](RegIdx rs2, RegIdx rs1, RegIdx rd) -> uint32_t {
    return (uint32_t{rs2 & 0x1FU} << 20) | (uint32_t{rs1 & 0x1FU} << 15) | (3U << 12) |
           (uint32_t{rd & 0x1FU} << 7) | 0x2FU;
  };
  auto emit_mcontrol6 = [&](std::vector<uint8_t>& out, RegIdx dst, RegIdx tmp, uint32_t lo_bits) {
    PushU32(out, EncodeAddi(6, 0, dst));
    PushU32(out, EncodeSlli(60, dst, dst));
    PushU32(out, EncodeAddi(static_cast<int32_t>(lo_bits), 0, tmp));
    PushU32(out, encode_or(tmp, dst, dst));
  };

  std::vector<uint8_t> image(0x7000, 0);
  auto write_at = [&](uint64_t addr, const std::vector<uint8_t>& bytes) {
    const size_t off = static_cast<size_t>(addr - kDramBase);
    ASSERT_LE(off + bytes.size(), image.size());
    std::memcpy(image.data() + off, bytes.data(), bytes.size());
  };

  // Helper code at `kExecPage` (`0x8000'2000`):
  //   +0: addi s0, s0, 1
  //   +4: addi s0, s0, 1
  //   +8: addi s1, s1, 1  <-- execute trigger armed here (`0x8000'2008`)
  //   +12: ret
  {
    std::vector<uint8_t> exec_fn;
    PushU32(exec_fn, EncodeAddi(1, 8, 8));
    PushU32(exec_fn, EncodeAddi(1, 8, 8));
    PushU32(exec_fn, EncodeAddi(1, 9, 9));
    PushU32(exec_fn, EncodeJalr(0, 1, 0));
    write_at(kExecPage, exec_fn);
  }

  // M-mode trap handler at `kMTrapAddr` (`0x8000'4000`):
  //   Increments trap counter `s10` (x26), records `mcause` -> `s2` (x18),
  //   `mtval` -> `s3` (x19), `mepc` -> `s4` (x20), advances `mepc += 4` to skip
  //   the trapped instruction, and returns via `mret` (re-enabling `MIE = MPIE`).
  {
    std::vector<uint8_t> mtrap;
    PushU32(mtrap, EncodeAddi(1, 26, 26));
    PushU32(mtrap, EncodeCsrrs(18, prism::csr::kMcause, 0));
    PushU32(mtrap, EncodeCsrrs(19, prism::csr::kMtval, 0));
    PushU32(mtrap, EncodeCsrrs(20, prism::csr::kMepc, 0));
    PushU32(mtrap, EncodeAddi(4, 20, 5));
    PushU32(mtrap, EncodeCsrrw(0, prism::csr::kMepc, 5));
    PushU32(mtrap, EncodeMret());
    write_at(kMTrapAddr, mtrap);
  }

  // S-mode trap handler at `kSTrapAddr` (`0x8000'5000`):
  //   Records `scause` -> `s5` (x21), `stval` -> `s6` (x22), increments `s11` (x27),
  //   writes `tohost = 1` to finish cleanly.
  {
    std::vector<uint8_t> strap;
    PushU32(strap, EncodeAddi(1, 27, 27));
    PushU32(strap, EncodeCsrrs(21, prism::csr::kScause, 0));
    PushU32(strap, EncodeCsrrs(22, prism::csr::kStval, 0));
    EmitLoadU32Addr(strap, 5, static_cast<uint32_t>(kTohostAddr));
    PushU32(strap, EncodeAddi(1, 0, 6));
    PushU32(strap, EncodeSd(0, 6, 5));
    PushU32(strap, EncodeJal(0, 0));
    write_at(kSTrapAddr, strap);
  }

  // S-mode entry at `kSCodeAddr` (`0x8000'6000`):
  //   Store `0x55` into `kDataPage + 0x40` (armed S-mode store trigger -> `kSTrapAddr`).
  {
    std::vector<uint8_t> scode;
    EmitLoadU32Addr(scode, 5, static_cast<uint32_t>(kDataPage + 0x40ULL));
    PushU32(scode, EncodeAddi(0x55, 0, 6));
    PushU32(scode, EncodeSd(0, 6, 5));
    PushU32(scode, EncodeJal(0, 0));
    write_at(kSCodeAddr, scode);
  }

  // Main M-mode program at `kDramBase`:
  std::vector<uint8_t> main_code;
  EmitLoadU32Addr(main_code, 5, static_cast<uint32_t>(kMTrapAddr));
  PushU32(main_code, EncodeCsrrw(0, prism::csr::kMtvec, 5));

  // Warm `kExecPage` TB and `kDataPage` SoftTLB (`read_tag` + `write_tag`) first.
  EmitLoadU32Addr(main_code, 10, static_cast<uint32_t>(kDataPage));
  PushU32(main_code, EncodeAddi(0x111, 0, 11));
  PushU32(main_code, EncodeSd(0, 11, 10));  // *[kDataPage] = 0x111
  PushU32(main_code, encode_ld(0, 10, 12));
  EmitLoadU32Addr(main_code, 13, static_cast<uint32_t>(kExecPage));
  PushU32(main_code, EncodeJalr(0, 13, 1));  // Warmup call: s0=2, s1=1

  // Stage 1: Arm Trigger 0 (`execute=1, m=1, exact`) at `kExecPage + 8`.
  PushU32(main_code, EncodeCsrrw(0, prism::csr::kTselect, 0));
  EmitLoadU32Addr(main_code, 5, static_cast<uint32_t>(kExecPage + 8ULL));
  PushU32(main_code, EncodeCsrrw(0, prism::csr::kTdata2, 5));
  emit_mcontrol6(main_code, 5, 6,
                 static_cast<uint32_t>(prism::csr::kMcontrol6M | prism::csr::kMcontrol6Execute));
  PushU32(main_code, EncodeCsrrw(0, prism::csr::kTdata1, 5));

  // With `MIE == 0`, native `action=0` trigger is suppressed -> `s1` increments to 2!
  PushU32(main_code, EncodeJalr(0, 13, 1));

  // Enable `mstatus.MIE = 1` -> next call traps BEFORE `kExecPage + 8` (`s1` stays 2!).
  PushU32(main_code, EncodeCsrrsi(0, prism::csr::kMstatus, 8U));
  PushU32(main_code, EncodeJalr(0, 13, 1));
  PushU32(main_code, EncodeCsrrs(23, prism::csr::kTdata1, 0));  // s7 = tdata1 (hit0 == 1)

  // Disarm Trigger 0.
  PushU32(main_code, EncodeCsrrw(0, prism::csr::kTdata1, 0));

  // Stage 2: Arm Trigger 1 NAPOT store trigger `[kDataPage..kDataPage+7]` (`tdata2 = kDataPage |
  // 3`).
  PushU32(main_code, EncodeAddi(1, 0, 5));
  PushU32(main_code, EncodeCsrrw(0, prism::csr::kTselect, 5));
  EmitLoadU32Addr(main_code, 5, static_cast<uint32_t>(kDataPage | 3ULL));
  PushU32(main_code, EncodeCsrrw(0, prism::csr::kTdata2, 5));
  emit_mcontrol6(main_code, 5, 6,
                 static_cast<uint32_t>(prism::csr::kMcontrol6MatchNapot | prism::csr::kMcontrol6M |
                                       prism::csr::kMcontrol6Store));
  PushU32(main_code, EncodeCsrrw(0, prism::csr::kTdata1, 5));

  // 2a: Store `0x222` to `kDataPage` -> traps pre-commit (memory stays `0x111`).
  PushU32(main_code, EncodeAddi(0x222, 0, 14));
  PushU32(main_code, EncodeSd(0, 14, 10));

  // 2b: `cbo.zero` on `kDataPage` -> traps pre-commit (memory stays `0x111`).
  PushU32(main_code, encode_cbo_zero(10));

  // 2c: Switch Trigger 1 to `load=1` and run `amoadd.d` -> traps pre-commit (memory stays `0x111`).
  emit_mcontrol6(main_code, 5, 6,
                 static_cast<uint32_t>(prism::csr::kMcontrol6MatchNapot | prism::csr::kMcontrol6M |
                                       prism::csr::kMcontrol6Load));
  PushU32(main_code, EncodeCsrrw(0, prism::csr::kTdata1, 5));
  PushU32(main_code, encode_amoadd_d(14, 10, 15));

  // Disarm Trigger 1.
  PushU32(main_code, EncodeCsrrw(0, prism::csr::kTdata1, 0));

  // Stage 3: Delegate `BREAKPOINT` (`medeleg[3] = 1`), arm Trigger 2 for S-mode
  // store at `kDataPage + 0x40`, configure PMP catch-all RWX for S-mode, and `mret`
  // into S-mode with `SIE = 1`.
  PushU32(main_code, EncodeAddi(8, 0, 5));
  PushU32(main_code, EncodeCsrrw(0, prism::csr::kMedeleg, 5));
  EmitLoadU32Addr(main_code, 5, static_cast<uint32_t>(kSTrapAddr));
  PushU32(main_code, EncodeCsrrw(0, prism::csr::kStvec, 5));

  PushU32(main_code, EncodeAddi(2, 0, 5));
  PushU32(main_code, EncodeCsrrw(0, prism::csr::kTselect, 5));
  EmitLoadU32Addr(main_code, 5, static_cast<uint32_t>(kDataPage + 0x40ULL));
  PushU32(main_code, EncodeCsrrw(0, prism::csr::kTdata2, 5));
  emit_mcontrol6(main_code, 5, 6,
                 static_cast<uint32_t>(prism::csr::kMcontrol6S | prism::csr::kMcontrol6Store));
  PushU32(main_code, EncodeCsrrw(0, prism::csr::kTdata1, 5));

  // `mstatus = (MPP=S << 11) | SIE(2)`, `mepc = kSCodeAddr`, `mret`.
  PushU32(main_code, EncodeAddi(1, 0, 5));
  PushU32(main_code, EncodeSlli(11, 5, 5));
  PushU32(main_code, EncodeAddi(2, 5, 5));
  PushU32(main_code, EncodeCsrrw(0, prism::csr::kMstatus, 5));
  EmitLoadU32Addr(main_code, 5, static_cast<uint32_t>(kSCodeAddr));
  PushU32(main_code, EncodeCsrrw(0, prism::csr::kMepc, 5));
  PushU32(main_code, EncodeMret());
  write_at(kDramBase, main_code);

  TempElfFile elf_file("sdtrig_e2e");
  WriteRv64Elf(elf_file.path, kDramBase, kDramBase, kTohostAddr, image);

  for (const auto mode : SupportedExecModes()) {
    MachineConfig cfg;
    cfg.kernel_path = elf_file.path.string();
    cfg.ram_mb = 4;
    cfg.exec_mode = mode;
    cfg.enable_htif = true;
    cfg.enable_stdin = false;
    cfg.max_insns = 20000;

    auto machine_res = Machine::Create(cfg);
    ASSERT_TRUE(machine_res.IsOk()) << machine_res.GetStatus().Message();
    Machine& machine = *machine_res.Value();
    const auto run_res = machine.Run();
    ASSERT_TRUE(run_res.IsOk()) << run_res.GetStatus().Message();
    EXPECT_EQ(run_res.Value(), 0);

    // Stage 1: `kExecPage + 0/+4` ran 3 times (`s0 == 6`), while `kExecPage + 8`
    // ran twice (warmup + MIE=0) and trapped before executing on the MIE=1 call (`s1 == 2`).
    EXPECT_EQ(machine.Cpu().gpr[8], 6ULL);
    EXPECT_EQ(machine.Cpu().gpr[9], 2ULL);
    EXPECT_NE(machine.Cpu().gpr[23] & prism::csr::kMcontrol6Hit0, 0ULL);

    // Stage 1 + Stage 2 produced 4 M-mode Breakpoint traps: exec, sd, cbo.zero, amoadd.d.
    EXPECT_EQ(machine.Cpu().gpr[26], 4ULL);
    EXPECT_EQ(machine.Cpu().gpr[18], static_cast<uint64_t>(prism::ExceptionCode::BREAKPOINT));
    EXPECT_EQ(machine.Cpu().gpr[19], kDataPage);

    // None of the trapped writes/cbo.zero/amoadd.d modified `kDataPage`.
    uint64_t data_val = 0;
    ASSERT_TRUE(machine.Bus().ReadPhys(kDataPage, 8, data_val));
    EXPECT_EQ(data_val, 0x111ULL);

    // Stage 3 delegated directly to S-mode `stvec` without modifying `kDataPage + 0x40`.
    EXPECT_EQ(machine.Cpu().gpr[27], 1ULL);
    EXPECT_EQ(machine.Cpu().gpr[21], static_cast<uint64_t>(prism::ExceptionCode::BREAKPOINT));
    EXPECT_EQ(machine.Cpu().gpr[22], kDataPage + 0x40ULL);
    uint64_t sdata_val = 0;
    ASSERT_TRUE(machine.Bus().ReadPhys(kDataPage + 0x40ULL, 8, sdata_val));
    EXPECT_EQ(sdata_val, 0ULL);
  }
}

}  // namespace
