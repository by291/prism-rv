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

#include "common/rv64_asm.hpp"
#include "core/cpu_state.hpp"
#include "core/csr.hpp"
#include "core/isa_config.hpp"
#include "core/runtime_helpers.hpp"
#include "core/status.hpp"
#include "core/types.hpp"
#include "devices/uart16550.hpp"
#include "jit/jit_target.hpp"
#include "loader/elf_loader.hpp"
#include "machine/hart_context.hpp"
#include "machine/machine.hpp"
#include "mmu/address_space.hpp"
#include "mmu/soft_tlb.hpp"

namespace {

using namespace prism::test_asm;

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
  PushU32(out, Lui(rd, hi20));
  if (lo12 != 0) {
    PushU32(out, Addi(rd, rd, lo12));
  }
  PushU32(out, Slli(rd, rd, 32U));
  PushU32(out, Srli(rd, rd, 32U));
}

// Emits a `uint64_t` immediate into `rd` using 12-bit/shift steps (clean for
// test constants such as `1 << 63` or `(1 << 63) | 5`).
void EmitLoadU64Const(std::vector<uint8_t>& out, RegIdx rd, uint64_t val) {
  // Simple bit-by-chunk construction using 11-bit chunks from MSB to LSB.
  PushU32(out, Addi(rd, 0, 0));
  bool started = false;
  for (int shift = 55; shift >= 0; shift -= 11) {
    const uint32_t chunk = static_cast<uint32_t>((val >> shift) & 0x7FFULL);
    if (started) {
      PushU32(out, Slli(rd, rd, 11U));
    }
    if (chunk != 0 || started) {
      if (chunk != 0) {
        PushU32(out, Addi(rd, rd, static_cast<int32_t>(chunk)));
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
  PushU32(code, Lui(10, static_cast<uint32_t>(kUartBase >> 12)));  // x10 = 0x1000_0000
  PushU32(code, Addi(12, 0, 'H'));
  PushU32(code, Sb(12, 10, 0));
  PushU32(code, Addi(12, 0, 'i'));
  PushU32(code, Sb(12, 10, 0));
  PushU32(code, Addi(12, 0, '\n'));
  PushU32(code, Sb(12, 10, 0));

  EmitLoadU32Addr(code, 11, static_cast<uint32_t>(kTohostAddr));
  PushU32(code, Addi(12, 0, 1));
  PushU32(code, Sd(12, 11, 0));
  PushU32(code, Jal(0, 0));  // j .

  WriteRv64Elf(elf_file.path, kDramBase, kDramBase, kDramBase, code, /*extra_bss_bytes=*/0x2000,
               kTohostAddr);

  for (const auto mode : SupportedExecModes()) {
    std::string uart_out;
    MachineConfig cfg;
    cfg.boot.kernel_path = elf_file.path.string();
    cfg.platform.ram_mb = 4;
    cfg.platform.exec_mode = mode;
    cfg.runtime.enable_htif = true;
    cfg.runtime.enable_stdin = false;
    cfg.runtime.uart_tx_callback = [&uart_out](uint8_t b) {
      uart_out.push_back(static_cast<char>(b));
    };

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
    PushU32(m_code, Addi(5, 0, 32));
    PushU32(m_code, Csrrw(0, prism::csr::kMideleg, 5));
    // stvec = 0x8000_0100
    EmitLoadU32Addr(m_code, 5, static_cast<uint32_t>(kSTrapVec));
    PushU32(m_code, Csrrw(0, prism::csr::kStvec, 5));
    // mcounteren = 7
    PushU32(m_code, Addi(5, 0, 7));
    PushU32(m_code, Csrrw(0, prism::csr::kMcounteren, 5));
    // menvcfg = (1ULL << 63) (STCE)
    PushU32(m_code, Addi(5, 0, 1));
    PushU32(m_code, Slli(5, 5, 63U));
    PushU32(m_code, Csrrw(0, prism::csr::kMenvcfg, 5));
    // stimecmp = time + 50
    PushU32(m_code, Csrrs(5, prism::csr::kTime, 0));
    PushU32(m_code, Addi(5, 5, 50));
    PushU32(m_code, Csrrw(0, prism::csr::kStimecmp, 5));
    // sie = (1 << 5) = 32
    PushU32(m_code, Addi(5, 0, 32));
    PushU32(m_code, Csrrw(0, prism::csr::kSie, 5));
    // mstatus.MPP = Supervisor (1 << 11 = 0x800)
    PushU32(m_code, Addi(5, 0, 1));
    PushU32(m_code, Slli(5, 5, 11U));
    PushU32(m_code, Csrrw(0, prism::csr::kMstatus, 5));
    // mepc = 0x8000_0080
    EmitLoadU32Addr(m_code, 5, static_cast<uint32_t>(kSModeEntry));
    PushU32(m_code, Csrrw(0, prism::csr::kMepc, 5));
    PushU32(m_code, Mret());

    ASSERT_LE(m_code.size(), 0x80U);
    write_prog(kDramBase, m_code);
  }

  // 2. S-mode main at 0x8000_0080.
  {
    std::vector<uint8_t> s_code;
    PushU32(s_code, Addi(20, 0, 0));                            // x20 = 0
    PushU32(s_code, Csrrsi(0, prism::csr::kSstatus, 1U << 1));  // sstatus.SIE = 1
    const size_t loop_off = s_code.size();
    PushU32(s_code, Wfi());
    // beq x20, x0, loop_off (backwards 4 bytes)
    PushU32(s_code, Beq(20, 0, -static_cast<int32_t>(s_code.size() - loop_off)));
    // Write 'D' to UART0
    PushU32(s_code, Lui(10, static_cast<uint32_t>(kUartBase >> 12)));
    PushU32(s_code, Addi(12, 0, 'D'));
    PushU32(s_code, Sb(12, 10, 0));
    // Write 1 to tohost
    EmitLoadU32Addr(s_code, 11, static_cast<uint32_t>(kTohostAddr));
    PushU32(s_code, Addi(12, 0, 1));
    PushU32(s_code, Sd(12, 11, 0));
    PushU32(s_code, Jal(0, 0));

    ASSERT_LE(s_code.size(), 0x80U);
    write_prog(kSModeEntry, s_code);
  }

  // 3. S-mode trap handler at 0x8000_0100.
  {
    std::vector<uint8_t> trap_code;
    // x6 = scause; x7 = (1ULL << 63) | 5
    PushU32(trap_code, Csrrs(6, prism::csr::kScause, 0));
    EmitLoadU64Const(trap_code, 7, (uint64_t{1} << 63) | 5ULL);
    const size_t beq_pos = trap_code.size();
    PushU32(trap_code, 0);  // Patched below once failure path size is known.
    // Failure path: write (2 << 1) | 1 = 5 to tohost and spin.
    EmitLoadU32Addr(trap_code, 11, static_cast<uint32_t>(kTohostAddr));
    PushU32(trap_code, Addi(12, 0, 5));
    PushU32(trap_code, Sd(12, 11, 0));
    PushU32(trap_code, Jal(0, 0));
    const int32_t skip_off = static_cast<int32_t>(trap_code.size() - beq_pos);
    const uint32_t beq_insn = Beq(6, 7, skip_off);
    std::memcpy(trap_code.data() + beq_pos, &beq_insn, sizeof(beq_insn));
    // Clear STIP by setting stimecmp = -1
    PushU32(trap_code, Addi(6, 0, -1));
    PushU32(trap_code, Csrrw(0, prism::csr::kStimecmp, 6));
    // Write 'T' to UART0
    PushU32(trap_code, Lui(10, static_cast<uint32_t>(kUartBase >> 12)));
    PushU32(trap_code, Addi(12, 0, 'T'));
    PushU32(trap_code, Sb(12, 10, 0));
    // Set x20 = 1 and sret
    PushU32(trap_code, Addi(20, 0, 1));
    PushU32(trap_code, Sret());

    write_prog(kSTrapVec, trap_code);
  }

  WriteRv64Elf(elf_file.path, kDramBase, kDramBase, kDramBase, image,
               /*extra_bss_bytes=*/0x2000, kTohostAddr);

  for (const auto mode : SupportedExecModes()) {
    std::string uart_out;
    MachineConfig cfg;
    cfg.boot.kernel_path = elf_file.path.string();
    cfg.platform.ram_mb = 4;
    cfg.platform.exec_mode = mode;
    cfg.runtime.enable_htif = true;
    cfg.runtime.enable_stdin = false;
    cfg.runtime.uart_tx_callback = [&uart_out](uint8_t b) {
      uart_out.push_back(static_cast<char>(b));
    };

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
    PushU32(code, Addi(12, 0, (5 << 1) | 1));  // exit code 5
    PushU32(code, Sd(12, 11, 0));
    PushU32(code, Jal(0, 0));
    WriteRv64Elf(fail_elf.path, kDramBase, kDramBase, kDramBase, code, 0x2000, kTohostAddr);
  }

  for (const auto mode : SupportedExecModes()) {
    MachineConfig cfg;
    cfg.boot.kernel_path = fail_elf.path.string();
    cfg.platform.ram_mb = 4;
    cfg.platform.exec_mode = mode;
    cfg.runtime.enable_htif = true;
    cfg.runtime.enable_stdin = false;

    auto machine_res = Machine::Create(cfg);
    ASSERT_TRUE(machine_res.IsOk()) << machine_res.GetStatus().Message();
    const auto run_res = machine_res.Value()->Run();
    ASSERT_TRUE(run_res.IsOk()) << run_res.GetStatus().Message();
    EXPECT_EQ(run_res.Value(), 5);
  }

  TempElfFile spin_elf("max_insns");
  {
    std::vector<uint8_t> code;
    PushU32(code, Addi(10, 10, 1));
    PushU32(code, Jal(0, -4));  // loop forever
    WriteRv64Elf(spin_elf.path, kDramBase, kDramBase, kDramBase, code);
  }

  for (const auto mode : SupportedExecModes()) {
    MachineConfig cfg;
    cfg.boot.kernel_path = spin_elf.path.string();
    cfg.platform.ram_mb = 4;
    cfg.platform.exec_mode = mode;
    cfg.runtime.enable_htif = false;
    cfg.runtime.enable_stdin = false;
    cfg.runtime.max_insns = 150;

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
    PushU32(m_code, Addi(5, 0, 512));
    PushU32(m_code, Csrrw(0, prism::csr::kMideleg, 5));
    // stvec = kSTrapVec
    EmitLoadU32Addr(m_code, 5, static_cast<uint32_t>(kSTrapVec));
    PushU32(m_code, Csrrw(0, prism::csr::kStvec, 5));
    // sie = (1 << 9) = 512 (SEIE)
    PushU32(m_code, Addi(5, 0, 512));
    PushU32(m_code, Csrrw(0, prism::csr::kSie, 5));
    // mstatus.MPP = Supervisor (1 << 11)
    PushU32(m_code, Addi(5, 0, 1));
    PushU32(m_code, Slli(5, 5, 11U));
    PushU32(m_code, Csrrw(0, prism::csr::kMstatus, 5));
    // mepc = kSModeEntry; mret
    EmitLoadU32Addr(m_code, 5, static_cast<uint32_t>(kSModeEntry));
    PushU32(m_code, Csrrw(0, prism::csr::kMepc, 5));
    PushU32(m_code, Mret());
    ASSERT_LE(m_code.size(), 0x80U);
    write_prog(kDramBase, m_code);
  }

  {
    std::vector<uint8_t> s_code;
    // Enable PLIC priority[10] = 1 at 0x0C00_0028
    PushU32(s_code, Lui(14, static_cast<uint32_t>(kPlicBase >> 12)));
    PushU32(s_code, Addi(5, 0, 1));
    PushU32(s_code, Sw(5, 14, 0x28));
    // Enable PLIC S-mode enable bit 10 at 0x0C00_2080
    PushU32(s_code, Lui(15, static_cast<uint32_t>((kPlicBase + 0x2000ULL) >> 12)));
    PushU32(s_code, Addi(5, 0, 1 << 10));
    PushU32(s_code, Sw(5, 15, 0x80));
    // S-mode threshold = 0 at 0x0C20_1000
    PushU32(s_code, Lui(16, static_cast<uint32_t>((kPlicBase + 0x201000ULL) >> 12)));
    PushU32(s_code, Sw(0, 16, 0));
    // Enable UART0 IER.RX (bit 0 = 1) at 0x1000_0001
    PushU32(s_code, Lui(10, static_cast<uint32_t>(kUartBase >> 12)));
    PushU32(s_code, Addi(5, 0, 1));
    PushU32(s_code, Sb(5, 10, 1));
    // Wait for interrupt (`while (x20 == 0) wfi;`)
    PushU32(s_code, Addi(20, 0, 0));
    PushU32(s_code, Csrrsi(0, prism::csr::kSstatus, 1U << 1));
    PushU32(s_code, Bne(20, 0, 12));  // bne x20, x0, +12 (skip wfi+j)
    PushU32(s_code, Wfi());
    PushU32(s_code, Jal(0, -8));
    // Exit via tohost = 1
    EmitLoadU32Addr(s_code, 11, static_cast<uint32_t>(kTohostAddr));
    PushU32(s_code, Addi(12, 0, 1));
    PushU32(s_code, Sd(12, 11, 0));
    PushU32(s_code, Jal(0, 0));
    ASSERT_LE(s_code.size(), 0x80U);
    write_prog(kSModeEntry, s_code);
  }

  {
    std::vector<uint8_t> trap_code;
    // Claim PLIC S-mode IRQ at 0x0C20_1004
    PushU32(trap_code, Lui(16, static_cast<uint32_t>((kPlicBase + 0x201000ULL) >> 12)));
    PushU32(trap_code, Lw(6, 16, 4));  // x6 = irq (10)
    // Read UART RBR and echo to THR
    PushU32(trap_code, Lui(10, static_cast<uint32_t>(kUartBase >> 12)));
    PushU32(trap_code, Lbu(7, 10, 0));
    PushU32(trap_code, Sb(7, 10, 0));
    // Complete PLIC IRQ
    PushU32(trap_code, Sw(6, 16, 4));
    PushU32(trap_code, Addi(20, 0, 1));
    PushU32(trap_code, Sret());
    write_prog(kSTrapVec, trap_code);
  }

  WriteRv64Elf(elf_file.path, kDramBase, kDramBase, kDramBase, image, 0x2000, kTohostAddr);

  for (const auto mode : SupportedExecModes()) {
    std::string uart_out;
    MachineConfig cfg;
    cfg.boot.kernel_path = elf_file.path.string();
    cfg.platform.ram_mb = 4;
    cfg.platform.exec_mode = mode;
    cfg.runtime.enable_htif = true;
    cfg.runtime.enable_stdin = false;
    cfg.runtime.uart_tx_callback = [&uart_out](uint8_t b) {
      uart_out.push_back(static_cast<char>(b));
    };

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
    PushU32(m_code, Addi(5, 0, 0xCF));
    PushU32(m_code, Sd(5, 14, 0));
    EmitLoadU64Const(m_code, 5, ((kDramBase >> 12) << 10) | 0xEFULL);
    PushU32(m_code, Sd(5, 14, 16));  // index 2 * 8 = 16

    // satp = (8ULL << 60) | (kRootPtAddr >> 12)
    EmitLoadU64Const(m_code, 5, (8ULL << 60) | (kRootPtAddr >> 12));
    PushU32(m_code, Csrrw(0, prism::csr::kSatp, 5));

    // mstatus.MPP = Supervisor (1 << 11)
    PushU32(m_code, Addi(5, 0, 1));
    PushU32(m_code, Slli(5, 5, 11U));
    PushU32(m_code, Csrrw(0, prism::csr::kMstatus, 5));

    EmitLoadU32Addr(m_code, 5, static_cast<uint32_t>(kSModeEntry));
    PushU32(m_code, Csrrw(0, prism::csr::kMepc, 5));
    PushU32(m_code, Mret());

    ASSERT_LE(m_code.size(), 0x80U);
    write_prog(kDramBase, m_code);
  }

  // S-mode main under Sv39: `sfence.vma`, call target ('1'), patch + `fence.i` + call ('2'),
  // patch without `fence.i` + call ('3'), exit via `tohost = 1`.
  {
    std::vector<uint8_t> s_code;
    PushU32(s_code, SfenceVma());
    PushU32(s_code, Lui(10, static_cast<uint32_t>(kUartBase >> 12)));
    EmitLoadU32Addr(s_code, 15, static_cast<uint32_t>(kTargetFn));

    PushU32(s_code, Jalr(1, 15, 0));  // writes '1'

    EmitLoadU64Const(s_code, 13, Addi(12, 0, '2'));
    PushU32(s_code, Sw(13, 15, 0));
    PushU32(s_code, FenceI());
    PushU32(s_code, Jalr(1, 15, 0));  // writes '2'

    EmitLoadU64Const(s_code, 13, Addi(12, 0, '3'));
    PushU32(s_code, Sw(13, 15, 0));   // SMC without fence.i
    PushU32(s_code, Jalr(1, 15, 0));  // writes '3'

    EmitLoadU32Addr(s_code, 11, static_cast<uint32_t>(kTohostAddr));
    PushU32(s_code, Addi(12, 0, 1));
    PushU32(s_code, Sd(12, 11, 0));
    PushU32(s_code, Jal(0, 0));

    ASSERT_LE(s_code.size(), 0x180U);
    write_prog(kSModeEntry, s_code);
  }

  // Target function at `0x8000_0200`: `addi x12, x0, '1'; sb x12, 0(x10); ret`.
  {
    std::vector<uint8_t> fn_code;
    PushU32(fn_code, Addi(12, 0, '1'));
    PushU32(fn_code, Sb(12, 10, 0));
    PushU32(fn_code, Jalr(0, 1, 0));
    write_prog(kTargetFn, fn_code);
  }

  WriteRv64Elf(elf_file.path, kDramBase, kDramBase, kDramBase, image, 0x5000, kTohostAddr);

  for (const auto mode : SupportedExecModes()) {
    std::string uart_out;
    MachineConfig cfg;
    cfg.boot.kernel_path = elf_file.path.string();
    cfg.platform.ram_mb = 4;
    cfg.platform.exec_mode = mode;
    cfg.runtime.enable_htif = true;
    cfg.runtime.enable_stdin = false;
    cfg.runtime.uart_tx_callback = [&uart_out](uint8_t b) {
      uart_out.push_back(static_cast<char>(b));
    };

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
  PushU32(code, Addi(11, 0, 64));
  PushU32(code, Addi(12, 0, 0));

  // loop: sd x11, 0(x10); lw x13, 0(x10); addw x12, x12, x13; fence.i; addi x11, x11, -1;
  //       bne x11, x0, loop
  const size_t loop_off = code.size();
  PushU32(code, Sd(11, 10, 0));
  PushU32(code, Lw(13, 10, 0));
  PushU32(code, Addw(12, 12, 13));
  PushU32(code, FenceI());
  PushU32(code, Addi(11, 11, -1));
  // bne x11, x0, loop
  const int32_t loop_rel = static_cast<int32_t>(loop_off) - static_cast<int32_t>(code.size());
  PushU32(code, Bne(11, 0, loop_rel));

  // Write sum into kDataAddr + 8, then tohost = 1.
  PushU32(code, Sd(12, 10, 8));
  EmitLoadU32Addr(code, 14, static_cast<uint32_t>(kTohostAddr));
  PushU32(code, Addi(15, 0, 1));
  PushU32(code, Sd(15, 14, 0));
  PushU32(code, Jal(0, 0));

  WriteRv64Elf(elf_file.path, kDramBase, kDramBase, kDramBase, code, 0x4000, kTohostAddr);

  MachineConfig cfg;
  cfg.boot.kernel_path = elf_file.path.string();
  cfg.platform.ram_mb = 4;
  cfg.platform.exec_mode = MachineConfig::ExecMode::JIT;
  cfg.debug.enable_inline_stats = true;
  cfg.runtime.enable_htif = true;
  cfg.runtime.enable_stdin = false;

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
    PushU32(code, Wfi());
    PushU32(code, Jal(0, -4));
    WriteRv64Elf(closed_from_start_elf.path, kDramBase, kDramBase, kDramBase, code);
  }

  TempElfFile closed_before_wfi_elf("wfi_closed_stdin_uart");
  {
    std::vector<uint8_t> code;
    PushU32(code, Lui(10, static_cast<uint32_t>(kUartBase >> 12)));
    PushU32(code, Addi(12, 0, 'W'));
    PushU32(code, Sb(12, 10, 0));
    PushU32(code, Wfi());
    PushU32(code, Jal(0, -4));
    WriteRv64Elf(closed_before_wfi_elf.path, kDramBase, kDramBase, kDramBase, code);
  }

  for (const auto mode : SupportedExecModes()) {
    {
      MachineConfig cfg;
      cfg.boot.kernel_path = closed_from_start_elf.path.string();
      cfg.platform.ram_mb = 4;
      cfg.platform.exec_mode = mode;
      cfg.runtime.enable_htif = false;
      cfg.runtime.enable_stdin = true;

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
      cfg.boot.kernel_path = closed_before_wfi_elf.path.string();
      cfg.platform.ram_mb = 4;
      cfg.platform.exec_mode = mode;
      cfg.runtime.enable_htif = false;
      cfg.runtime.enable_stdin = true;
      cfg.runtime.uart_tx_callback = [&stdin_guard, &closed](uint8_t b) {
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
  PushU32(code, Addi(10, 0, 42));
  PushU32(code, Jal(0, -8));
  WriteRv64Elf(elf_file.path, kDramBase, kDramBase, kDramBase, code);

  for (const auto mode : SupportedExecModes()) {
    MachineConfig cfg;
    cfg.boot.kernel_path = elf_file.path.string();
    cfg.platform.ram_mb = 4;
    cfg.platform.exec_mode = mode;
    cfg.runtime.enable_htif = false;
    cfg.runtime.enable_stdin = false;
    cfg.runtime.max_insns = 2;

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
    cfg.boot.kernel_path = "/nonexistent/kernel.elf";
    cfg.platform.ram_mb = 0;
    const auto res = Machine::Create(cfg);
    EXPECT_FALSE(res.IsOk());
    EXPECT_EQ(res.GetStatus().Code(), prism::ErrorCode::INVALID_ARGUMENT);
  }
  {
    MachineConfig cfg;
    cfg.boot.kernel_path = "/nonexistent/kernel.elf";
    cfg.platform.isa_str = "rv32i";
    const auto res = Machine::Create(cfg);
    EXPECT_FALSE(res.IsOk());
    EXPECT_EQ(res.GetStatus().Code(), prism::ErrorCode::INVALID_ARGUMENT);
  }
  {
    // Reserved but unimplemented ISA extension (`V`) must be rejected cleanly
    // at machine creation rather than silently advertised in `misa`/DTB.
    for (const char* isa : {"rv64gcv", "rv64gcv_zbb"}) {
      MachineConfig cfg;
      cfg.boot.kernel_path = "/nonexistent/kernel.elf";
      cfg.platform.isa_str = isa;
      const auto res = Machine::Create(cfg);
      EXPECT_FALSE(res.IsOk()) << "Expected rejection for unimplemented ISA: " << isa;
      EXPECT_EQ(res.GetStatus().Code(), prism::ErrorCode::INVALID_ARGUMENT);
    }
  }
  {
    // Unknown or empty `--trace` channel tokens must be rejected at machine
    // creation instead of being silently ignored.
    for (const char* bad_trace : {"foo", "tb,", ",irq", "tb,,trap", "tb,bogus"}) {
      MachineConfig cfg;
      cfg.boot.kernel_path = "/nonexistent/kernel.elf";
      cfg.debug.trace_channels = bad_trace;
      const auto res = Machine::Create(cfg);
      EXPECT_FALSE(res.IsOk()) << "Expected rejection for invalid --trace: " << bad_trace;
      EXPECT_EQ(res.GetStatus().Code(), prism::ErrorCode::INVALID_ARGUMENT);
    }

    // Valid `--trace` channels pass validation and proceed to kernel loading.
    MachineConfig cfg;
    cfg.boot.kernel_path = "/nonexistent/kernel.elf";
    cfg.debug.trace_channels = "tb,trap,irq";
    const auto res = Machine::Create(cfg);
    EXPECT_FALSE(res.IsOk());
    EXPECT_EQ(res.GetStatus().Code(), prism::ErrorCode::IO_ERROR);
  }
  {
    MachineConfig cfg;
    cfg.boot.kernel_path = "/nonexistent/kernel.elf";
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
  TempElfFile elf_file("rv64gc_fp_frm_fs_cache");
  std::vector<uint8_t> code;

  // 0x00: `mtvec = kDramBase + 0x80` (`auipc t0, 0; addi t0, t0, 0x80; csrw mtvec, t0`).
  PushU32(code, Auipc(5, 0U));
  PushU32(code, Addi(5, 5, 0x80));
  PushU32(code, Csrrw(0, prism::csr::kMtvec, 5));
  // 0x0C: enable `mstatus.FS = Initial` (`0x2000`).
  PushU32(code, Lui(5, 2U));
  PushU32(code, Csrrs(0, prism::csr::kMstatus, 5));
  // 0x14: `t1 = 3`, `t2 = 2`, `s0 = 0` (loop_head success count), `s1 = 0` (trap count).
  PushU32(code, Addi(6, 0, 3));
  PushU32(code, Addi(7, 0, 2));
  PushU32(code, Addi(8, 0, 0));
  PushU32(code, Addi(9, 0, 0));
  // 0x24: `f0 = 3.0`, `f1 = 2.0`.
  PushU32(code, FcvtDW(0, 6, 0U));  // fcvt.d.w f0, t1
  PushU32(code, FcvtDW(1, 7, 0U));  // fcvt.d.w f1, t2

  // 0x2C (`loop_head`): `fadd.d f2, f0, f1` (rm = 7 = DYN) + `fcvt.w.d a0, f2`.
  const size_t loop_head = code.size();
  PushU32(code, FaddD(2, 0, 1, 7U));  // fadd.d   f2, f0, f1 (DYN)
  PushU32(code, FcvtWD(10, 2, 0U));   // fcvt.w.d a0, f2 -> 5
  PushU32(code, Addi(8, 8, 1));       // s0 += 1
  // If `s0 == 2` (resumed cleanly after `frm=5->0` `mret`), skip to `fs_test`.
  PushU32(code, Addi(14, 0, 2));  // a4 = 2
  PushU32(code, Beq(8, 14, 12));  // beq s0, a4, +12 -> fs_test
  // First pass (`s0 == 1`): write reserved `frm = 5` and jump back to `loop_head`.
  PushU32(code, Csrrwi(0, prism::csr::kFrm, 5));
  PushU32(code, Jal(0, static_cast<int32_t>(loop_head) - static_cast<int32_t>(code.size())));

  // `fs_test`: clear `mstatus.FS` (`Dirty -> Off` via `csrrc mstatus, 0x6000`).
  PushU32(code, Lui(5, 6U));  // t0 = 0x6000
  PushU32(code, Csrrc(0, prism::csr::kMstatus, 5));
  // `fs_probe`: traps while `FS == Off`; handler sets `FS = Clean` and `mret`s here,
  // after which `fadd.d` succeeds and transitions `FS -> Dirty`.
  PushU32(code, FaddD(3, 0, 1, 0U));  // fadd.d   f3, f0, f1 (RNE)
  PushU32(code, FcvtWD(15, 3, 0U));   // fcvt.w.d a5, f3 -> 5
  // Signal `tohost = 1` and halt.
  PushU32(code, Lui(12, 0x80001U));
  PushU32(code, Slli(12, 12, 32U));
  PushU32(code, Srli(12, 12, 32U));
  PushU32(code, Addi(13, 0, 1));
  PushU32(code, Sd(13, 12, 0));
  PushU32(code, Jal(0, 0));

  ASSERT_LE(code.size(), 0x80U);
  while (code.size() < 0x80U) {
    PushU32(code, Nop());
  }

  // 0x80 (`trap_handler`): records `mcause` in `a1`, increments `s1`:
  //   - Trap #1 (`s1 == 1`): restore `frm = 0` and `mret` back to `loop_head`.
  //   - Trap #2 (`s1 == 2`): set `mstatus.FS = Clean` (`0x4000`) and `mret` back to `fs_probe`.
  PushU32(code, Csrrs(11, prism::csr::kMcause, 0));
  PushU32(code, Addi(9, 9, 1));   // s1 += 1
  PushU32(code, Addi(14, 0, 1));
  PushU32(code, Beq(9, 14, 16));  // if s1 == 1 -> restore_frm
  // Trap #2: set `mstatus.FS = Clean` (`0x4000`) and `mret`.
  PushU32(code, Lui(5, 4U));
  PushU32(code, Csrrs(0, prism::csr::kMstatus, 5));
  PushU32(code, Mret());
  // Trap #1 (`restore_frm`): restore `frm = 0` and `mret`.
  PushU32(code, Csrrwi(0, prism::csr::kFrm, 0));
  PushU32(code, Mret());

  WriteRv64Elf(elf_file.path, kDramBase, kDramBase, kTohostAddr, code);

  for (const auto mode : SupportedExecModes()) {
    MachineConfig cfg;
    cfg.boot.kernel_path = elf_file.path.string();
    cfg.platform.ram_mb = 4;
    cfg.platform.exec_mode = mode;
    cfg.runtime.enable_htif = true;
    cfg.runtime.enable_stdin = false;
    cfg.runtime.max_insns = 10000;

    EXPECT_EQ(cfg.platform.isa_str,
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
  PushU32(code, Auipc(5, 0U));
  PushU32(code, Addi(5, 5, 0x40));
  PushU32(code, Csrrw(0, prism::csr::kMtvec, 5));
  PushU32(code, Flw(0, 0, 0));  // flw f0, 0(x0) -> IllegalInstruction
  PushU32(code, Jal(0, 0));

  while (code.size() < 0x40U) {
    PushU32(code, Nop());
  }
  // 0x40 (`trap_handler`): capture `mcause` in `a0`, write `tohost = 1`, spin.
  PushU32(code, Csrrs(10, prism::csr::kMcause, 0));
  PushU32(code, Lui(12, 0x80001U));
  PushU32(code, Slli(12, 12, 32U));
  PushU32(code, Srli(12, 12, 32U));
  PushU32(code, Addi(13, 0, 1));
  PushU32(code, Sd(13, 12, 0));
  PushU32(code, Jal(0, 0));

  WriteRv64Elf(elf_file.path, kDramBase, kDramBase, kTohostAddr, code);

  for (const auto mode : SupportedExecModes()) {
    MachineConfig cfg;
    cfg.boot.kernel_path = elf_file.path.string();
    cfg.platform.isa_str = "rv64imac_zicsr_zifencei_zicntr_sstc";
    cfg.platform.ram_mb = 4;
    cfg.platform.exec_mode = mode;
    cfg.runtime.enable_htif = true;
    cfg.runtime.enable_stdin = false;
    cfg.runtime.max_insns = 10000;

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
  PushU32(code, Lui(5, 0x0C000U));
  PushU32(code, Addi(6, 0, 1));
  PushU32(code, Sw(6, 5, 40));
  PushU32(code, Lui(5, 0x0C002U));
  PushU32(code, Addi(6, 0, 1024));
  PushU32(code, Sw(6, 5, 0));
  PushU32(code, Lui(5, 0x0C200U));
  PushU32(code, Sw(0, 5, 0));

  // Enable UART RX IRQ (`IER = 1`) and transmit `'R'` so the test thread knows
  // the guest is armed and about to park in `WFI`.
  PushU32(code, Lui(7, static_cast<uint32_t>(kUartBase >> 12)));
  PushU32(code, Addi(6, 0, 1));
  PushU32(code, Sb(6, 7, 1));  // UART IER = RX_ENABLE
  PushU32(code, Addi(6, 0, 'R'));
  PushU32(code, Sb(6, 7, 0));  // UART THR = 'R'

  // Enable `mie.MEIE` (`1 << 11 = 2048`) with `mstatus.MIE = 0` so `WFI` wakes
  // locally on PLIC IRQ 10 without needing a trap handler, then read RBR into `a0`
  // and trigger clean poweroff via SiFive Test (`0x0010_0000 = 0x5555`).
  PushU32(code, Lui(6, 1U));
  PushU32(code, Srli(6, 6, 1U));  // x6 = 2048 (`MEIE`)
  PushU32(code, Csrrw(0, prism::csr::kMie, 6));
  PushU32(code, Wfi());
  PushU32(code, Lbu(10, 7, 0));      // lbu a0, 0(x7) (UART RBR)

  PushU32(code, Lui(8, 0x00100U));   // SiFive Test base (`0x100000`)
  PushU32(code, Lui(9, 0x5U));       // 0x5000
  PushU32(code, Addi(9, 9, 0x555));  // 0x5555 (`kSifiveFinisherPass`)
  PushU32(code, Sw(9, 8, 0));
  PushU32(code, Jal(0, 0));

  WriteRv64Elf(elf_file.path, kDramBase, kDramBase, kDramBase, code);

  for (const auto mode : SupportedExecModes()) {
    ScopedStdinRedirect stdin_guard;
    ASSERT_TRUE(stdin_guard.RedirectToOpenPipe());
    const int write_fd = stdin_guard.WriteEndFd();
    ASSERT_GE(write_fd, 0);

    std::atomic<bool> sender_started{false};
    std::thread sender;

    MachineConfig cfg;
    cfg.boot.kernel_path = elf_file.path.string();
    cfg.platform.ram_mb = 4;
    cfg.platform.exec_mode = mode;
    cfg.runtime.enable_htif = false;
    cfg.runtime.enable_stdin = true;
    cfg.runtime.uart_tx_callback = [&](uint8_t b) {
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
  PushU32(code, Csrrs(5, prism::csr::kMscratch, 0));
  const size_t bne_csr_fail_pos = code.size();
  PushU32(code, 0U);  // Placeholder: `bne x5, x0, fail`

  // Check DRAM[0x8001_0000] == 0.
  EmitLoadU32Addr(code, 6, static_cast<uint32_t>(kScratchAddr));
  PushU32(code, Lw(5, 6, 0));
  const size_t bne_dram_fail_pos = code.size();
  PushU32(code, 0U);  // Placeholder: `bne x5, x0, fail`

  // Dirty both `mscratch` and DRAM[0x8001_0000] before rebooting.
  PushU32(code, Addi(5, 0, 0x5A));
  PushU32(code, Csrrw(0, prism::csr::kMscratch, 5));
  PushU32(code, Sw(5, 6, 0));

  // Emit boot marker `'B'` to UART0 THR and poll LSR.DR (`0x1000_0005` bit 0).
  PushU32(code, Lui(7, static_cast<uint32_t>(kUartBase >> 12)));
  PushU32(code, Addi(5, 0, 'B'));
  PushU32(code, Sb(5, 7, 0));
  PushU32(code, Lbu(5, 7, 5));   // x5 = UART LSR
  PushU32(code, Andi(5, 5, 1));  // andi x5, x5, 1 (`LSR.DR`)

  // Prepare SiFive Test base (`0x0010_0000`).
  PushU32(code, Lui(8, 0x00100U));
  const size_t bne_pass_pos = code.size();
  PushU32(code, 0U);  // Placeholder: `bne x5, x0, do_pass`

  // Warm reboot path: write `0x7777` (`kSifiveFinisherReset`).
  PushU32(code, Lui(9, 0x7U));
  PushU32(code, Addi(9, 9, 0x777));
  PushU32(code, Sw(9, 8, 0));
  PushU32(code, Jal(0, 0));

  // Clean poweroff path (`do_pass`): write `0x5555` (`kSifiveFinisherPass`).
  const size_t pass_label = code.size();
  PushU32(code, Lui(9, 0x5U));
  PushU32(code, Addi(9, 9, 0x555));
  PushU32(code, Sw(9, 8, 0));
  PushU32(code, Jal(0, 0));

  // Failure path (`fail`): write `(1 << 16) | 0x3333` (`kSifiveFinisherFail`).
  const size_t fail_label = code.size();
  PushU32(code, Lui(9, 0x13U));
  PushU32(code, Addi(9, 9, 0x333));
  PushU32(code, Sw(9, 8, 0));
  PushU32(code, Jal(0, 0));

  patch_u32(code, bne_csr_fail_pos, Bne(5, 0, static_cast<int32_t>(fail_label - bne_csr_fail_pos)));
  patch_u32(code, bne_dram_fail_pos,
            Bne(5, 0, static_cast<int32_t>(fail_label - bne_dram_fail_pos)));
  patch_u32(code, bne_pass_pos, Bne(5, 0, static_cast<int32_t>(pass_label - bne_pass_pos)));

  WriteRv64Elf(elf_file.path, kDramBase, kDramBase, kDramBase, code);

  for (const auto mode : SupportedExecModes()) {
    // 1. Default warm reboot: boots twice with clean DRAM & CSRs, then powers off cleanly.
    {
      std::string tx_log;
      Machine* raw_machine = nullptr;

      MachineConfig cfg;
      cfg.boot.kernel_path = elf_file.path.string();
      cfg.platform.ram_mb = 4;
      cfg.platform.exec_mode = mode;
      cfg.runtime.enable_stdin = false;
      cfg.platform.no_reboot = false;
      cfg.runtime.uart_tx_callback = [&](uint8_t b) {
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
      cfg.boot.kernel_path = elf_file.path.string();
      cfg.platform.ram_mb = 4;
      cfg.platform.exec_mode = mode;
      cfg.runtime.enable_stdin = false;
      cfg.platform.no_reboot = true;
      cfg.runtime.uart_tx_callback = [&](uint8_t b) { tx_log.push_back(static_cast<char>(b)); };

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
      cfg.boot.kernel_path = elf_file.path.string();
      cfg.platform.ram_mb = 4;
      cfg.platform.exec_mode = mode;
      cfg.runtime.enable_stdin = false;
      cfg.platform.no_reboot = false;
      cfg.runtime.max_insns = 200ULL;
      cfg.runtime.uart_tx_callback = [&](uint8_t b) { tx_log.push_back(static_cast<char>(b)); };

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
  PushU32(boot, Csrrw(0, prism::csr::kMtvec, 5));
  // Configure Entry 0 = 4 KiB NAPOT `0x8000'2000..0x8000'2FFF` (`R|X`).
  EmitLoadU32Addr(boot, 5, static_cast<uint32_t>((kSubPageAddr >> 2) | 0x1FFULL));
  PushU32(boot, Csrrw(0, prism::csr::kPmpaddr0, 5));
  PushU32(boot, Addi(5, 0,
                     static_cast<int32_t>(prism::csr::kPmpModeNapot | prism::csr::kPmpR |
                                          prism::csr::kPmpX)));
  PushU32(boot, Csrrw(0, prism::csr::kPmpcfg0, 5));
  // `s0(x8) = 0` (loop iterations at `0x8000'2000`), `s1(x9) = 0` (hits at `0x8000'2010`),
  // `a2(x12) = 0` (trap stage counter).
  PushU32(boot, Addi(8, 0, 0));
  PushU32(boot, Addi(9, 0, 0));
  PushU32(boot, Addi(12, 0, 0));
  // Prepare `mstatus.MPP = Supervisor (1 << 11)` and `mepc = kSubPageAddr`, then `mret`.
  PushU32(boot, Lui(5, 0x1U));    // t0 = 0x1000
  PushU32(boot, Srli(5, 5, 1U));  // t0 = 0x800 (`MPP = S`)
  PushU32(boot, Csrrw(0, prism::csr::kMstatus, 5));
  EmitLoadU32Addr(boot, 5, static_cast<uint32_t>(kSubPageAddr));
  PushU32(boot, Csrrw(0, prism::csr::kMepc, 5));
  PushU32(boot, Mret());
  write_at(kDramBase, boot);

  // --- S-mode code at `kSubPageAddr` (`0x8000'2000`) ---
  // `0x8000'2000`: addi s0, s0, 1
  // `0x8000'2004`: jal x0, +12  (jumps to `0x8000'2010` on SAME 4 KiB page)
  std::vector<uint8_t> sub_lo;
  PushU32(sub_lo, Addi(8, 8, 1));
  PushU32(sub_lo, Jal(0, 12));
  write_at(kSubPageAddr, sub_lo);

  // `0x8000'2010`: addi s1, s1, 1; addi t0, x0, 4; beq s1, t0, +8; jal x0, -28 (`0x8000'2000`);
  // ecall
  std::vector<uint8_t> sub_hi;
  PushU32(sub_hi, Addi(9, 9, 1));  // +0x00: s1++
  PushU32(sub_hi, Addi(5, 0, 4));  // +0x04: t0 = 4
  PushU32(sub_hi, Beq(9, 5, 8));   // +0x08: if s1 == 4 -> +0x10 (ecall)
  PushU32(sub_hi, Jal(0, -28));    // +0x0C: loop back to `0x8000'2000` (warms SAME_PAGE)
  PushU32(sub_hi, Ecall());        // +0x10: ecall
  write_at(kSubPageTarget, sub_hi);

  // --- M-mode self-locking test at `kSelfLockAddr` (`0x8000'3000`) ---
  // `0x8000'3000`: csrw pmpcfg0, t0 (locks NA4 `[0x8000'3004..+3]` with `L=1, RWX=0`)
  // `0x8000'3004`: addi s4(x20), x0, 99 (MUST NOT execute!)
  std::vector<uint8_t> self_lock;
  PushU32(self_lock, Csrrw(0, prism::csr::kPmpcfg0, 5));
  PushU32(self_lock, Addi(20, 0, 99));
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
  PushU32(trap, Addi(12, 0, 1));                                         // a2 = 1
  EmitLoadU32Addr(trap, 5,
                  static_cast<uint32_t>((kSubPageAddr >> 2) | 0x1ULL));  // tz=1 -> 16B NAPOT
  PushU32(trap, Csrrw(0, prism::csr::kPmpaddr0, 5));
  EmitLoadU32Addr(trap, 5, static_cast<uint32_t>(kSubPageAddr));
  PushU32(trap, Csrrw(0, prism::csr::kMepc, 5));
  PushU32(trap, Mret());

  // Stage 1:
  const size_t stage1_off = trap.size();
  PushU32(trap, Addi(12, 0, 2));                     // a2 = 2
  PushU32(trap, Csrrs(18, prism::csr::kMcause, 0));  // s2 = mcause
  PushU32(trap, Csrrs(19, prism::csr::kMtval, 0));   // s3 = mtval
  // Set `pmpaddr1 = kSelfLockVictim >> 2`, and prepare `t0 = (L | NA4) << 8 | Entry0_cfg`.
  EmitLoadU32Addr(trap, 6, static_cast<uint32_t>(kSelfLockVictim >> 2));
  PushU32(trap, Csrrw(0, static_cast<uint16_t>(prism::csr::kPmpaddr0 + 1U), 6));
  const uint32_t lock_cfg =
      static_cast<uint32_t>(prism::csr::kPmpModeNapot | prism::csr::kPmpR | prism::csr::kPmpX) |
      (static_cast<uint32_t>(prism::csr::kPmpL | prism::csr::kPmpModeNa4) << 8);
  EmitLoadU32Addr(trap, 5, lock_cfg);  // t0 = lock_cfg
  EmitLoadU32Addr(trap, 6, static_cast<uint32_t>(kSelfLockAddr));
  PushU32(trap, Jalr(0, 6, 0));        // jr t1 -> `0x8000'3000`

  // Stage 2:
  const size_t stage2_off = trap.size();
  PushU32(trap, Csrrs(21, prism::csr::kMcause, 0));  // s5 = mcause
  PushU32(trap, Csrrs(22, prism::csr::kMtval, 0));   // s6 = mtval
  EmitLoadU32Addr(trap, 5, static_cast<uint32_t>(kTohostAddr));
  PushU32(trap, Addi(6, 0, 1));
  PushU32(trap, Sd(6, 5, 0));  // *tohost = 1 (pass)
  PushU32(trap, Jal(0, 0));    // halt spin

  // Patch stage dispatch branches.
  auto patch_u32 = [&](size_t off, uint32_t inst) {
    std::memcpy(trap.data() + off, &inst, sizeof(inst));
  };
  patch_u32(b_stage1_idx, Addi(6, 0, 1));
  patch_u32(b_stage1_idx + 4U, Beq(12, 6, static_cast<int32_t>(stage1_off - (b_stage1_idx + 4U))));
  patch_u32(b_stage2_idx, Addi(6, 0, 2));
  patch_u32(b_stage2_idx + 4U, Beq(12, 6, static_cast<int32_t>(stage2_off - (b_stage2_idx + 4U))));
  write_at(kTrapHandlerAddr, trap);

  TempElfFile elf_file("pmp_subpage_exec");
  WriteRv64Elf(elf_file.path, kDramBase, kDramBase, kTohostAddr, image);

  for (const auto mode : SupportedExecModes()) {
    MachineConfig cfg;
    cfg.boot.kernel_path = elf_file.path.string();
    cfg.platform.ram_mb = 4;
    cfg.platform.exec_mode = mode;
    cfg.runtime.enable_htif = true;
    cfg.runtime.enable_stdin = false;
    cfg.runtime.max_insns = 10000;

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

  auto emit_mcontrol6 = [&](std::vector<uint8_t>& out, RegIdx dst, RegIdx tmp, uint32_t lo_bits) {
    PushU32(out, Addi(dst, 0, 6));
    PushU32(out, Slli(dst, dst, 60U));
    PushU32(out, Addi(tmp, 0, static_cast<int32_t>(lo_bits)));
    PushU32(out, Or(dst, dst, tmp));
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
    PushU32(exec_fn, Addi(8, 8, 1));
    PushU32(exec_fn, Addi(8, 8, 1));
    PushU32(exec_fn, Addi(9, 9, 1));
    PushU32(exec_fn, Jalr(0, 1, 0));
    write_at(kExecPage, exec_fn);
  }

  // M-mode trap handler at `kMTrapAddr` (`0x8000'4000`):
  //   Increments trap counter `s10` (x26), records `mcause` -> `s2` (x18),
  //   `mtval` -> `s3` (x19), `mepc` -> `s4` (x20), advances `mepc += 4` to skip
  //   the trapped instruction, and returns via `mret` (re-enabling `MIE = MPIE`).
  {
    std::vector<uint8_t> mtrap;
    PushU32(mtrap, Addi(26, 26, 1));
    PushU32(mtrap, Csrrs(18, prism::csr::kMcause, 0));
    PushU32(mtrap, Csrrs(19, prism::csr::kMtval, 0));
    PushU32(mtrap, Csrrs(20, prism::csr::kMepc, 0));
    PushU32(mtrap, Addi(5, 20, 4));
    PushU32(mtrap, Csrrw(0, prism::csr::kMepc, 5));
    PushU32(mtrap, Mret());
    write_at(kMTrapAddr, mtrap);
  }

  // S-mode trap handler at `kSTrapAddr` (`0x8000'5000`):
  //   Records `scause` -> `s5` (x21), `stval` -> `s6` (x22), increments `s11` (x27),
  //   writes `tohost = 1` to finish cleanly.
  {
    std::vector<uint8_t> strap;
    PushU32(strap, Addi(27, 27, 1));
    PushU32(strap, Csrrs(21, prism::csr::kScause, 0));
    PushU32(strap, Csrrs(22, prism::csr::kStval, 0));
    EmitLoadU32Addr(strap, 5, static_cast<uint32_t>(kTohostAddr));
    PushU32(strap, Addi(6, 0, 1));
    PushU32(strap, Sd(6, 5, 0));
    PushU32(strap, Jal(0, 0));
    write_at(kSTrapAddr, strap);
  }

  // S-mode entry at `kSCodeAddr` (`0x8000'6000`):
  //   Store `0x55` into `kDataPage + 0x40` (armed S-mode store trigger -> `kSTrapAddr`).
  {
    std::vector<uint8_t> scode;
    EmitLoadU32Addr(scode, 5, static_cast<uint32_t>(kDataPage + 0x40ULL));
    PushU32(scode, Addi(6, 0, 0x55));
    PushU32(scode, Sd(6, 5, 0));
    PushU32(scode, Jal(0, 0));
    write_at(kSCodeAddr, scode);
  }

  // Main M-mode program at `kDramBase`:
  std::vector<uint8_t> main_code;
  EmitLoadU32Addr(main_code, 5, static_cast<uint32_t>(kMTrapAddr));
  PushU32(main_code, Csrrw(0, prism::csr::kMtvec, 5));

  // Warm `kExecPage` TB and `kDataPage` SoftTLB (`read_tag` + `write_tag`) first.
  EmitLoadU32Addr(main_code, 10, static_cast<uint32_t>(kDataPage));
  PushU32(main_code, Addi(11, 0, 0x111));
  PushU32(main_code, Sd(11, 10, 0));  // *[kDataPage] = 0x111
  PushU32(main_code, Ld(12, 10, 0));
  EmitLoadU32Addr(main_code, 13, static_cast<uint32_t>(kExecPage));
  PushU32(main_code, Jalr(1, 13, 0));  // Warmup call: s0=2, s1=1

  // Stage 1: Arm Trigger 0 (`execute=1, m=1, exact`) at `kExecPage + 8`.
  PushU32(main_code, Csrrw(0, prism::csr::kTselect, 0));
  EmitLoadU32Addr(main_code, 5, static_cast<uint32_t>(kExecPage + 8ULL));
  PushU32(main_code, Csrrw(0, prism::csr::kTdata2, 5));
  emit_mcontrol6(main_code, 5, 6,
                 static_cast<uint32_t>(prism::csr::kMcontrol6M | prism::csr::kMcontrol6Execute));
  PushU32(main_code, Csrrw(0, prism::csr::kTdata1, 5));

  // With `MIE == 0`, native `action=0` trigger is suppressed -> `s1` increments to 2!
  PushU32(main_code, Jalr(1, 13, 0));

  // Enable `mstatus.MIE = 1` -> next call traps BEFORE `kExecPage + 8` (`s1` stays 2!).
  PushU32(main_code, Csrrsi(0, prism::csr::kMstatus, 8U));
  PushU32(main_code, Jalr(1, 13, 0));
  PushU32(main_code, Csrrs(23, prism::csr::kTdata1, 0));  // s7 = tdata1 (hit0 == 1)

  // Disarm Trigger 0.
  PushU32(main_code, Csrrw(0, prism::csr::kTdata1, 0));

  // Stage 2: Arm Trigger 1 NAPOT store trigger `[kDataPage..kDataPage+7]` (`tdata2 = kDataPage |
  // 3`).
  PushU32(main_code, Addi(5, 0, 1));
  PushU32(main_code, Csrrw(0, prism::csr::kTselect, 5));
  EmitLoadU32Addr(main_code, 5, static_cast<uint32_t>(kDataPage | 3ULL));
  PushU32(main_code, Csrrw(0, prism::csr::kTdata2, 5));
  emit_mcontrol6(main_code, 5, 6,
                 static_cast<uint32_t>(prism::csr::kMcontrol6MatchNapot | prism::csr::kMcontrol6M |
                                       prism::csr::kMcontrol6Store));
  PushU32(main_code, Csrrw(0, prism::csr::kTdata1, 5));

  // 2a: Store `0x222` to `kDataPage` -> traps pre-commit (memory stays `0x111`).
  PushU32(main_code, Addi(14, 0, 0x222));
  PushU32(main_code, Sd(14, 10, 0));

  // 2b: `cbo.zero` on `kDataPage` -> traps pre-commit (memory stays `0x111`).
  PushU32(main_code, CboZero(10));

  // 2c: Switch Trigger 1 to `load=1` and run `amoadd.d` -> traps pre-commit (memory stays `0x111`).
  emit_mcontrol6(main_code, 5, 6,
                 static_cast<uint32_t>(prism::csr::kMcontrol6MatchNapot | prism::csr::kMcontrol6M |
                                       prism::csr::kMcontrol6Load));
  PushU32(main_code, Csrrw(0, prism::csr::kTdata1, 5));
  PushU32(main_code, AmoaddD(15, 10, 14));

  // Disarm Trigger 1.
  PushU32(main_code, Csrrw(0, prism::csr::kTdata1, 0));

  // Stage 3: Delegate `BREAKPOINT` (`medeleg[3] = 1`), arm Trigger 2 for S-mode
  // store at `kDataPage + 0x40`, configure PMP catch-all RWX for S-mode, and `mret`
  // into S-mode with `SIE = 1`.
  PushU32(main_code, Addi(5, 0, 8));
  PushU32(main_code, Csrrw(0, prism::csr::kMedeleg, 5));
  EmitLoadU32Addr(main_code, 5, static_cast<uint32_t>(kSTrapAddr));
  PushU32(main_code, Csrrw(0, prism::csr::kStvec, 5));

  PushU32(main_code, Addi(5, 0, 2));
  PushU32(main_code, Csrrw(0, prism::csr::kTselect, 5));
  EmitLoadU32Addr(main_code, 5, static_cast<uint32_t>(kDataPage + 0x40ULL));
  PushU32(main_code, Csrrw(0, prism::csr::kTdata2, 5));
  emit_mcontrol6(main_code, 5, 6,
                 static_cast<uint32_t>(prism::csr::kMcontrol6S | prism::csr::kMcontrol6Store));
  PushU32(main_code, Csrrw(0, prism::csr::kTdata1, 5));

  // `mstatus = (MPP=S << 11) | SIE(2)`, `mepc = kSCodeAddr`, `mret`.
  PushU32(main_code, Addi(5, 0, 1));
  PushU32(main_code, Slli(5, 5, 11U));
  PushU32(main_code, Addi(5, 5, 2));
  PushU32(main_code, Csrrw(0, prism::csr::kMstatus, 5));
  EmitLoadU32Addr(main_code, 5, static_cast<uint32_t>(kSCodeAddr));
  PushU32(main_code, Csrrw(0, prism::csr::kMepc, 5));
  PushU32(main_code, Mret());
  write_at(kDramBase, main_code);

  TempElfFile elf_file("sdtrig_e2e");
  WriteRv64Elf(elf_file.path, kDramBase, kDramBase, kTohostAddr, image);

  for (const auto mode : SupportedExecModes()) {
    MachineConfig cfg;
    cfg.boot.kernel_path = elf_file.path.string();
    cfg.platform.ram_mb = 4;
    cfg.platform.exec_mode = mode;
    cfg.runtime.enable_htif = true;
    cfg.runtime.enable_stdin = false;
    cfg.runtime.max_insns = 20000;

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

TEST(MachineElfTest, HartContextResetToBootWarmRebootFlushesMmuBankAndNapotState) {
  constexpr size_t kTestDramSize = 512ULL * 1024ULL;
  AddressSpace bus(kDramBase, kTestDramSize);

  const prism::IsaConfig isa = prism::IsaConfig::Parse("rv64gc_zicntr_sstc_svnapot_svpbmt").Value();
  const prism::RuntimeHelperTable helpers = prism::MakeDefaultRuntimeHelpers();

  constexpr uint32_t kHartId = 2U;
  prism::HartContext hart(kHartId, isa, helpers, bus, /*on_code_page_write=*/{},
                          /*smp_mode=*/false);

  // Page tables at `+0x0000..+0x2FFF` and two 64 KiB-aligned physical blocks at
  // `+0x10000` (pre-reboot NAPOT target) and `+0x20000` (post-reboot remapped target).
  constexpr Addr kL2Pt = kDramBase + 0x0000ULL;
  constexpr Addr kL1Pt = kDramBase + 0x1000ULL;
  constexpr Addr kL0Pt = kDramBase + 0x2000ULL;
  constexpr Addr kOldPhysBase = kDramBase + 0x10000ULL;
  constexpr Addr kNewPhysBase = kDramBase + 0x20000ULL;
  constexpr Addr kVaBase = 0x0001'0000ULL;

  constexpr uint64_t kPteV = 1ULL << 0;
  constexpr uint64_t kPteR = 1ULL << 1;
  constexpr uint64_t kPteW = 1ULL << 2;
  constexpr uint64_t kPteA = 1ULL << 6;
  constexpr uint64_t kPteD = 1ULL << 7;
  constexpr uint64_t kPteNapot = 1ULL << 63;
  constexpr uint64_t kRwAd = kPteV | kPteR | kPteW | kPteA | kPteD;

  auto write_u64 = [&](Addr paddr, uint64_t v) { ASSERT_TRUE(bus.WritePhys(paddr, 8U, v)); };

  // Wire Sv39 L2 -> L1 -> L0 for `kVaBase` (`vpn2 = 0`, `vpn1 = 0`, `vpn0 = 16..31`).
  write_u64(kL2Pt + (0ULL * 8ULL), ((kL1Pt >> 12) << 10) | kPteV);
  write_u64(kL1Pt + (0ULL * 8ULL), ((kL0Pt >> 12) << 10) | kPteV);
  const uint64_t napot_pte = (((kOldPhysBase >> 12) | 0x8ULL) << 10) | kRwAd | kPteNapot;
  for (uint64_t pg = 0ULL; pg < 16ULL; ++pg) {
    const uint64_t vpn0 = ((kVaBase + pg * prism::kPageSize) >> 12) & 0x1FFULL;
    write_u64(kL0Pt + (vpn0 * 8ULL), napot_pte);
  }

  constexpr uint64_t kOldValue = 0x1122'3344'5566'7788ULL;
  constexpr uint64_t kNewValue0 = 0x99AA'BBCC'DDEE'FF00ULL;
  constexpr uint64_t kNewValue1 = 0xCAFE'BABE'DEAD'BEEFULL;
  write_u64(kOldPhysBase, kOldValue);
  write_u64(kNewPhysBase, kNewValue0);
  write_u64(kNewPhysBase + prism::kPageSize, kNewValue1);

  // 1. Cold boot, then switch to S-mode Sv39 and populate a 64 KiB `Svnapot` SoftTLB entry.
  const prism::HartBootParams boot_params{
      .entry_pc = kDramBase + 0x4000ULL,
      .dtb_addr = kDramBase + 0x8000ULL,
      .fw_dynamic_info_addr = kDramBase + 0x9000ULL,
  };
  hart.ResetToBoot(boot_params, /*is_warm_reboot=*/false);
  EXPECT_EQ(hart.tlb.ActiveBank(), prism::TlbBank::MACHINE);

  const uint64_t sv39_satp =
      (prism::csr::kSatpModeSv39 << prism::csr::kSatpModeShift) | (kL2Pt >> 12);
  hart.cpu.priv = PrivMode::SUPERVISOR;
  ASSERT_TRUE(hart.csrs.WriteWithChanges(prism::csr::kSatp, hart.cpu, sv39_satp).ok);

  uint64_t loaded = 0ULL;
  ASSERT_TRUE(hart.mmu.Load(hart.cpu, hart.csrs, kVaBase, 8U, loaded));
  EXPECT_EQ(loaded, kOldValue);
  EXPECT_EQ(hart.tlb.ActiveBank(), prism::TlbBank::SUPERVISOR);
  EXPECT_EQ(hart.tlb.EntryFor(prism::TlbBank::SUPERVISOR, kVaBase).read_tag, kVaBase);

  // Dirty preserved counters/pointers and volatile runtime state before warm reboot.
  int jump_cache_sentinel = 0;
  hart.cpu.tlb_hits = 42ULL;
  hart.cpu.indirect_cache_hits = 77ULL;
  hart.cpu.jump_cache_ptr = &jump_cache_sentinel;
  hart.cpu.trap_pending = true;
  hart.cpu.debug_exit_pending = true;
  hart.env.wfi_requested = true;
  hart.env.suppress_gdb_watchpoints_once = true;
  hart.env.gdb_watch_info = prism::WatchpointHit{prism::WatchpointType::WRITE, kVaBase};
  hart.last_instret = 1234ULL;
  hart.tick_remainder = 9ULL;
  {
    std::lock_guard<std::mutex> lock(hart.smc_mu);
    hart.pending_smc_pages.push_back(kOldPhysBase);
    hart.has_pending_smc.store(true, std::memory_order_release);
  }

  // 2. Warm reboot must flush all 4 SoftTLB banks, clear `Mmu::bank_ctx_` and
  //    `has_napot_tlb_entry_`, drain SMC queues, preserve JIT counters/pointers,
  //    and restore M-mode boot ABI registers.
  hart.ResetToBoot(boot_params, /*is_warm_reboot=*/true);

  EXPECT_EQ(hart.cpu.pc, boot_params.entry_pc);
  EXPECT_EQ(hart.cpu.priv, PrivMode::MACHINE);
  EXPECT_EQ(hart.cpu.mhartid, kHartId);
  EXPECT_EQ(hart.cpu.gpr[10], kHartId);
  EXPECT_EQ(hart.cpu.gpr[11], boot_params.dtb_addr);
  EXPECT_EQ(hart.cpu.gpr[12], boot_params.fw_dynamic_info_addr);
  EXPECT_EQ(hart.cpu.tlb_ptr, hart.tlb.Data());
  EXPECT_EQ(hart.cpu.machine_ptr, &hart.env);
  EXPECT_EQ(hart.cpu.tlb_hits, 42ULL);
  EXPECT_EQ(hart.cpu.indirect_cache_hits, 77ULL);
  EXPECT_EQ(hart.cpu.jump_cache_ptr, &jump_cache_sentinel);
  EXPECT_FALSE(hart.cpu.trap_pending);
  EXPECT_FALSE(hart.cpu.debug_exit_pending);
  EXPECT_FALSE(hart.env.wfi_requested);
  EXPECT_FALSE(hart.env.suppress_gdb_watchpoints_once);
  EXPECT_EQ(hart.env.gdb_watch_info.addr, 0ULL);
  EXPECT_EQ(hart.last_instret, 0ULL);
  EXPECT_EQ(hart.tick_remainder, 0ULL);
  EXPECT_FALSE(hart.has_pending_smc.load(std::memory_order_acquire));
  EXPECT_TRUE(hart.pending_smc_pages.empty());
  EXPECT_EQ(hart.csrs.Satp(), 0ULL);
  EXPECT_EQ(hart.tlb.ActiveBank(), prism::TlbBank::MACHINE);
  EXPECT_EQ(hart.tlb.EntryFor(prism::TlbBank::SUPERVISOR, kVaBase).read_tag, prism::kInvalidTlbTag);

  // 3. Re-enable Sv39 with the SAME `satp` after remapping `kVaBase` and
  //    `kVaBase + 4 KiB` as plain 4 KiB pages: no stale TLB hit occurs, and
  //    `FlushTlbVaddr(kVaBase)` flushes only the single 4 KiB slot (proving
  //    `has_napot_tlb_entry_` was cleared by `mmu.FlushAllTlb()`).
  const uint64_t vpn0_page0 = (kVaBase >> 12) & 0x1FFULL;
  const uint64_t vpn0_page1 = ((kVaBase + prism::kPageSize) >> 12) & 0x1FFULL;
  write_u64(kL0Pt + (vpn0_page0 * 8ULL), ((kNewPhysBase >> 12) << 10) | kRwAd);
  write_u64(kL0Pt + (vpn0_page1 * 8ULL), (((kNewPhysBase + prism::kPageSize) >> 12) << 10) | kRwAd);

  hart.cpu.priv = PrivMode::SUPERVISOR;
  ASSERT_TRUE(hart.csrs.WriteWithChanges(prism::csr::kSatp, hart.cpu, sv39_satp).ok);

  loaded = 0ULL;
  ASSERT_TRUE(hart.mmu.Load(hart.cpu, hart.csrs, kVaBase, 8U, loaded));
  EXPECT_EQ(loaded, kNewValue0);
  ASSERT_TRUE(hart.mmu.Load(hart.cpu, hart.csrs, kVaBase + prism::kPageSize, 8U, loaded));
  EXPECT_EQ(loaded, kNewValue1);
  EXPECT_EQ(hart.tlb.EntryFor(prism::TlbBank::SUPERVISOR, kVaBase).read_tag, kVaBase);
  EXPECT_EQ(hart.tlb.EntryFor(prism::TlbBank::SUPERVISOR, kVaBase + prism::kPageSize).read_tag,
            kVaBase + prism::kPageSize);

  hart.mmu.FlushTlbVaddr(kVaBase);
  EXPECT_EQ(hart.tlb.EntryFor(prism::TlbBank::SUPERVISOR, kVaBase).read_tag, prism::kInvalidTlbTag);
  EXPECT_EQ(hart.tlb.EntryFor(prism::TlbBank::SUPERVISOR, kVaBase + prism::kPageSize).read_tag,
            kVaBase + prism::kPageSize);
}

}  // namespace
