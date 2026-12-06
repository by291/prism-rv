// =============================================================================
// tests/unit/test_machine_elf.cpp — ELF64 Loader & Machine Execution Tests
// =============================================================================

#include <gtest/gtest.h>

#include <unistd.h>

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <elfio/elfio.hpp>

#include "core/csr.hpp"
#include "core/machine.hpp"
#include "core/types.hpp"
#include "loader/elf_loader.hpp"
#include "mmu/address_space.hpp"

namespace {

using prism::Addr;
using prism::AddressSpace;
using prism::LoadedElf;
using prism::Machine;
using prism::MachineConfig;
using prism::PrivMode;
using prism::RegIdx;

constexpr Addr kDramBase = 0x8000'0000ULL;
constexpr Addr kUartBase = 0x1000'0000ULL;
constexpr Addr kTohostAddr = 0x8000'1000ULL;

// -----------------------------------------------------------------------------
// Compact RV64 Instruction Encoders
// -----------------------------------------------------------------------------

constexpr uint32_t encode_i(int32_t imm12, RegIdx rs1, uint32_t funct3, RegIdx rd,
                            uint32_t opcode) {
    return ((static_cast<uint32_t>(imm12) & 0xFFFU) << 20) | (uint32_t{rs1 & 0x1FU} << 15) |
           ((funct3 & 0x7U) << 12) | (uint32_t{rd & 0x1FU} << 7) | (opcode & 0x7FU);
}

constexpr uint32_t encode_s(int32_t imm12, RegIdx rs2, RegIdx rs1, uint32_t funct3,
                            uint32_t opcode) {
    const uint32_t u = static_cast<uint32_t>(imm12);
    return (((u >> 5) & 0x7FU) << 25) | (uint32_t{rs2 & 0x1FU} << 20) |
           (uint32_t{rs1 & 0x1FU} << 15) | ((funct3 & 0x7U) << 12) | ((u & 0x1FU) << 7) |
           (opcode & 0x7FU);
}

constexpr uint32_t encode_b(int32_t imm13, RegIdx rs2, RegIdx rs1, uint32_t funct3,
                            uint32_t opcode) {
    const uint32_t u = static_cast<uint32_t>(imm13);
    return (((u >> 12) & 1U) << 31) | (((u >> 5) & 0x3FU) << 25) | (uint32_t{rs2 & 0x1FU} << 20) |
           (uint32_t{rs1 & 0x1FU} << 15) | ((funct3 & 0x7U) << 12) | (((u >> 1) & 0xFU) << 8) |
           (((u >> 11) & 1U) << 7) | (opcode & 0x7FU);
}

constexpr uint32_t encode_u(uint32_t imm20, RegIdx rd, uint32_t opcode) {
    return ((imm20 & 0xFFFFFU) << 12) | (uint32_t{rd & 0x1FU} << 7) | (opcode & 0x7FU);
}

constexpr uint32_t encode_j(int32_t imm21, RegIdx rd, uint32_t opcode) {
    const uint32_t u = static_cast<uint32_t>(imm21);
    return (((u >> 20) & 1U) << 31) | (((u >> 1) & 0x3FFU) << 21) | (((u >> 11) & 1U) << 20) |
           (((u >> 12) & 0xFFU) << 12) | (uint32_t{rd & 0x1FU} << 7) | (opcode & 0x7FU);
}

constexpr uint32_t encode_lui(uint32_t imm20, RegIdx rd) {
    return encode_u(imm20, rd, 0x37U);
}
constexpr uint32_t encode_addi(int32_t imm12, RegIdx rs1, RegIdx rd) {
    return encode_i(imm12, rs1, 0U, rd, 0x13U);
}
constexpr uint32_t encode_slli(uint32_t shamt, RegIdx rs1, RegIdx rd) {
    return encode_i(static_cast<int32_t>(shamt & 0x3FU), rs1, 1U, rd, 0x13U);
}
constexpr uint32_t encode_srli(uint32_t shamt, RegIdx rs1, RegIdx rd) {
    return encode_i(static_cast<int32_t>(shamt & 0x3FU), rs1, 5U, rd, 0x13U);
}
constexpr uint32_t encode_sb(int32_t imm12, RegIdx rs2, RegIdx rs1) {
    return encode_s(imm12, rs2, rs1, 0U, 0x23U);
}
constexpr uint32_t encode_sd(int32_t imm12, RegIdx rs2, RegIdx rs1) {
    return encode_s(imm12, rs2, rs1, 3U, 0x23U);
}
constexpr uint32_t encode_lbu(int32_t imm12, RegIdx rs1, RegIdx rd) {
    return encode_i(imm12, rs1, 4U, rd, 0x03U);
}
constexpr uint32_t encode_sw(int32_t imm12, RegIdx rs2, RegIdx rs1) {
    return encode_s(imm12, rs2, rs1, 2U, 0x23U);
}
constexpr uint32_t encode_lw(int32_t imm12, RegIdx rs1, RegIdx rd) {
    return encode_i(imm12, rs1, 2U, rd, 0x03U);
}
constexpr uint32_t encode_beq(int32_t imm13, RegIdx rs2, RegIdx rs1) {
    return encode_b(imm13, rs2, rs1, 0U, 0x63U);
}
constexpr uint32_t encode_jal(int32_t imm21, RegIdx rd) {
    return encode_j(imm21, rd, 0x6FU);
}

constexpr uint32_t encode_csrrw(RegIdx rd, uint16_t csr, RegIdx rs1) {
    return encode_i(static_cast<int32_t>(csr), rs1, 1U, rd, 0x73U);
}
constexpr uint32_t encode_csrrs(RegIdx rd, uint16_t csr, RegIdx rs1) {
    return encode_i(static_cast<int32_t>(csr), rs1, 2U, rd, 0x73U);
}
constexpr uint32_t encode_csrrsi(RegIdx rd, uint16_t csr, uint8_t zimm) {
    return encode_i(static_cast<int32_t>(csr), static_cast<RegIdx>(zimm & 0x1FU), 6U, rd, 0x73U);
}

constexpr uint32_t encode_mret() {
    return 0x3020'0073U;
}
constexpr uint32_t encode_sret() {
    return 0x1020'0073U;
}
constexpr uint32_t encode_wfi() {
    return 0x1050'0073U;
}
constexpr uint32_t encode_sfence_vma() {
    return 0x1200'0073U;
}
constexpr uint32_t encode_fence_i() {
    return 0x0000'100FU;
}
constexpr uint32_t encode_jalr(int32_t imm12, RegIdx rs1, RegIdx rd) {
    return encode_i(imm12, rs1, 0U, rd, 0x67U);
}

void push_u32(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFFU));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFU));
    out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFU));
    out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFU));
}

// Emits instructions to materialize a 32-bit unsigned address >= 0x8000_0000
// (with bit 31 = 1) into `rd` without sign-extension into bits [63:32].
void emit_load_u32_addr(std::vector<uint8_t>& out, RegIdx rd, uint32_t addr) {
    const uint32_t hi20 = (addr + 0x800U) >> 12;
    const int32_t lo12 = static_cast<int32_t>(addr) - static_cast<int32_t>(hi20 << 12);
    push_u32(out, encode_lui(hi20, rd));
    if (lo12 != 0) {
        push_u32(out, encode_addi(lo12, rd, rd));
    }
    push_u32(out, encode_slli(32, rd, rd));
    push_u32(out, encode_srli(32, rd, rd));
}

// Emits a `uint64_t` immediate into `rd` using 12-bit/shift steps (clean for
// test constants such as `1 << 63` or `(1 << 63) | 5`).
void emit_load_u64_const(std::vector<uint8_t>& out, RegIdx rd, uint64_t val) {
    // Simple bit-by-chunk construction using 11-bit chunks from MSB to LSB.
    push_u32(out, encode_addi(0, 0, rd));
    bool started = false;
    for (int shift = 55; shift >= 0; shift -= 11) {
        const uint32_t chunk = static_cast<uint32_t>((val >> shift) & 0x7FFULL);
        if (started) {
            push_u32(out, encode_slli(11, rd, rd));
        }
        if (chunk != 0 || started) {
            if (chunk != 0) {
                push_u32(out, encode_addi(static_cast<int32_t>(chunk), rd, rd));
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

void write_rv64_elf(const std::filesystem::path& path, Addr entry_pc, Addr segment_paddr,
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
    write_rv64_elf(elf_file.path, kDramBase, kDramBase, kDramBase, code, /*extra_bss_bytes=*/64,
                   kTohostAddr);

    AddressSpace bus(kDramBase, 1024ULL * 1024ULL);
    // Pre-fill DRAM after code with non-zero bytes to prove `.bss` is zeroed.
    uint8_t* bss_ptr = bus.dram_host_ptr(kDramBase + code.size(), 64);
    ASSERT_NE(bss_ptr, nullptr);
    std::memset(bss_ptr, 0xAA, 64);

    const LoadedElf loaded = prism::load_elf64(elf_file.path.string(), bus);
    EXPECT_EQ(loaded.entry_pc, kDramBase);
    ASSERT_TRUE(loaded.tohost_addr.has_value());
    EXPECT_EQ(*loaded.tohost_addr, kTohostAddr);

    uint64_t word = 0;
    ASSERT_TRUE(bus.read_phys(kDramBase, 8, word));
    EXPECT_EQ(word, 0x00000073'00000013ULL);

    for (size_t i = 0; i < 64; ++i) {
        uint64_t b = 0xFF;
        ASSERT_TRUE(bus.read_phys(kDramBase + code.size() + i, 1, b));
        EXPECT_EQ(b, 0ULL) << "bss offset " << i;
    }
}

TEST(ElfLoaderTest, RejectsMissingOrInvalidElfAndHandlesMissingTohost) {
    AddressSpace bus(kDramBase, 1024ULL * 1024ULL);
    EXPECT_THROW(prism::load_elf64("/nonexistent/path/to/kernel.elf", bus), std::runtime_error);

    TempElfFile no_tohost("no_tohost");
    write_rv64_elf(no_tohost.path, kDramBase, kDramBase, kDramBase, {0x13, 0x00, 0x00, 0x00}, 0,
                   std::nullopt);
    const LoadedElf loaded = prism::load_elf64(no_tohost.path.string(), bus);
    EXPECT_EQ(loaded.entry_pc, kDramBase);
    EXPECT_FALSE(loaded.tohost_addr.has_value());

    TempElfFile elf32("elf32");
    write_rv64_elf(elf32.path, kDramBase, kDramBase, kDramBase, {0x13, 0x00, 0x00, 0x00}, 0,
                   std::nullopt, ELFIO::ELFCLASS32, ELFIO::EM_RISCV);
    EXPECT_THROW(prism::load_elf64(elf32.path.string(), bus), std::runtime_error);

    TempElfFile wrong_arch("wrong_arch");
    write_rv64_elf(wrong_arch.path, kDramBase, kDramBase, kDramBase, {0x90, 0x90, 0x90, 0x90}, 0,
                   std::nullopt, ELFIO::ELFCLASS64, ELFIO::EM_X86_64);
    EXPECT_THROW(prism::load_elf64(wrong_arch.path.string(), bus), std::runtime_error);

    TempElfFile out_of_ram("out_of_ram");
    write_rv64_elf(out_of_ram.path, kDramBase + 0x1000'0000ULL, kDramBase + 0x1000'0000ULL,
                   kDramBase + 0x1000'0000ULL, {0x13, 0x00, 0x00, 0x00});
    EXPECT_THROW(prism::load_elf64(out_of_ram.path.string(), bus), std::runtime_error);
}

TEST(MachineElfTest, HelloUartAndHtifPassInIrInterpAndJit) {
    TempElfFile elf_file("hello_uart");

    // RV64 program at 0x8000_0000:
    //   Write "Hi\n" to UART0 (0x1000_0000), write `1` to `tohost` (0x8000_1000), spin `j .`.
    std::vector<uint8_t> code;
    push_u32(code, encode_lui(static_cast<uint32_t>(kUartBase >> 12), 10));  // x10 = 0x1000_0000
    push_u32(code, encode_addi('H', 0, 12));
    push_u32(code, encode_sb(0, 12, 10));
    push_u32(code, encode_addi('i', 0, 12));
    push_u32(code, encode_sb(0, 12, 10));
    push_u32(code, encode_addi('\n', 0, 12));
    push_u32(code, encode_sb(0, 12, 10));

    emit_load_u32_addr(code, 11, static_cast<uint32_t>(kTohostAddr));
    push_u32(code, encode_addi(1, 0, 12));
    push_u32(code, encode_sd(0, 12, 11));
    push_u32(code, encode_jal(0, 0));  // j .

    write_rv64_elf(elf_file.path, kDramBase, kDramBase, kDramBase, code, /*extra_bss_bytes=*/0x2000,
                   kTohostAddr);

    for (const auto mode : {MachineConfig::ExecMode::IrInterp, MachineConfig::ExecMode::Jit}) {
        std::string uart_out;
        MachineConfig cfg;
        cfg.kernel_path = elf_file.path.string();
        cfg.ram_mb = 4;
        cfg.exec_mode = mode;
        cfg.enable_htif = true;
        cfg.enable_stdin = false;
        cfg.uart_tx_callback = [&uart_out](uint8_t b) { uart_out.push_back(static_cast<char>(b)); };

        Machine machine(cfg);
        const int exit_code = machine.run();
        EXPECT_EQ(exit_code, 0);
        EXPECT_EQ(uart_out, "Hi\n");
        EXPECT_GT(machine.stats().guest_insns, 0ULL);
        if (mode == MachineConfig::ExecMode::Jit) {
            EXPECT_GT(machine.stats().tbs_compiled, 0ULL);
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
        push_u32(m_code, encode_addi(32, 0, 5));
        push_u32(m_code, encode_csrrw(0, prism::csr::kMideleg, 5));
        // stvec = 0x8000_0100
        emit_load_u32_addr(m_code, 5, static_cast<uint32_t>(kSTrapVec));
        push_u32(m_code, encode_csrrw(0, prism::csr::kStvec, 5));
        // mcounteren = 7
        push_u32(m_code, encode_addi(7, 0, 5));
        push_u32(m_code, encode_csrrw(0, prism::csr::kMcounteren, 5));
        // menvcfg = (1ULL << 63) (STCE)
        push_u32(m_code, encode_addi(1, 0, 5));
        push_u32(m_code, encode_slli(63, 5, 5));
        push_u32(m_code, encode_csrrw(0, prism::csr::kMenvcfg, 5));
        // stimecmp = time + 50
        push_u32(m_code, encode_csrrs(5, prism::csr::kTime, 0));
        push_u32(m_code, encode_addi(50, 5, 5));
        push_u32(m_code, encode_csrrw(0, prism::csr::kStimecmp, 5));
        // sie = (1 << 5) = 32
        push_u32(m_code, encode_addi(32, 0, 5));
        push_u32(m_code, encode_csrrw(0, prism::csr::kSie, 5));
        // mstatus.MPP = Supervisor (1 << 11 = 0x800)
        push_u32(m_code, encode_addi(1, 0, 5));
        push_u32(m_code, encode_slli(11, 5, 5));
        push_u32(m_code, encode_csrrw(0, prism::csr::kMstatus, 5));
        // mepc = 0x8000_0080
        emit_load_u32_addr(m_code, 5, static_cast<uint32_t>(kSModeEntry));
        push_u32(m_code, encode_csrrw(0, prism::csr::kMepc, 5));
        push_u32(m_code, encode_mret());

        ASSERT_LE(m_code.size(), 0x80U);
        write_prog(kDramBase, m_code);
    }

    // 2. S-mode main at 0x8000_0080.
    {
        std::vector<uint8_t> s_code;
        push_u32(s_code, encode_addi(0, 0, 20));                            // x20 = 0
        push_u32(s_code, encode_csrrsi(0, prism::csr::kSstatus, 1U << 1));  // sstatus.SIE = 1
        const size_t loop_off = s_code.size();
        push_u32(s_code, encode_wfi());
        // beq x20, x0, loop_off (backwards 4 bytes)
        push_u32(s_code, encode_beq(-static_cast<int32_t>(s_code.size() - loop_off), 0, 20));
        // Write 'D' to UART0
        push_u32(s_code, encode_lui(static_cast<uint32_t>(kUartBase >> 12), 10));
        push_u32(s_code, encode_addi('D', 0, 12));
        push_u32(s_code, encode_sb(0, 12, 10));
        // Write 1 to tohost
        emit_load_u32_addr(s_code, 11, static_cast<uint32_t>(kTohostAddr));
        push_u32(s_code, encode_addi(1, 0, 12));
        push_u32(s_code, encode_sd(0, 12, 11));
        push_u32(s_code, encode_jal(0, 0));

        ASSERT_LE(s_code.size(), 0x80U);
        write_prog(kSModeEntry, s_code);
    }

    // 3. S-mode trap handler at 0x8000_0100.
    {
        std::vector<uint8_t> trap_code;
        // x6 = scause; x7 = (1ULL << 63) | 5
        push_u32(trap_code, encode_csrrs(6, prism::csr::kScause, 0));
        emit_load_u64_const(trap_code, 7, (uint64_t{1} << 63) | 5ULL);
        const size_t beq_pos = trap_code.size();
        push_u32(trap_code, 0);  // Patched below once failure path size is known.
        // Failure path: write (2 << 1) | 1 = 5 to tohost and spin.
        emit_load_u32_addr(trap_code, 11, static_cast<uint32_t>(kTohostAddr));
        push_u32(trap_code, encode_addi(5, 0, 12));
        push_u32(trap_code, encode_sd(0, 12, 11));
        push_u32(trap_code, encode_jal(0, 0));
        const int32_t skip_off = static_cast<int32_t>(trap_code.size() - beq_pos);
        const uint32_t beq_insn = encode_beq(skip_off, 7, 6);
        std::memcpy(trap_code.data() + beq_pos, &beq_insn, sizeof(beq_insn));
        // Clear STIP by setting stimecmp = -1
        push_u32(trap_code, encode_addi(-1, 0, 6));
        push_u32(trap_code, encode_csrrw(0, prism::csr::kStimecmp, 6));
        // Write 'T' to UART0
        push_u32(trap_code, encode_lui(static_cast<uint32_t>(kUartBase >> 12), 10));
        push_u32(trap_code, encode_addi('T', 0, 12));
        push_u32(trap_code, encode_sb(0, 12, 10));
        // Set x20 = 1 and sret
        push_u32(trap_code, encode_addi(1, 0, 20));
        push_u32(trap_code, encode_sret());

        write_prog(kSTrapVec, trap_code);
    }

    write_rv64_elf(elf_file.path, kDramBase, kDramBase, kDramBase, image,
                   /*extra_bss_bytes=*/0x2000, kTohostAddr);

    for (const auto mode : {MachineConfig::ExecMode::IrInterp, MachineConfig::ExecMode::Jit}) {
        std::string uart_out;
        MachineConfig cfg;
        cfg.kernel_path = elf_file.path.string();
        cfg.ram_mb = 4;
        cfg.exec_mode = mode;
        cfg.enable_htif = true;
        cfg.enable_stdin = false;
        cfg.uart_tx_callback = [&uart_out](uint8_t b) { uart_out.push_back(static_cast<char>(b)); };

        Machine machine(cfg);
        const int exit_code = machine.run();
        EXPECT_EQ(exit_code, 0);
        EXPECT_EQ(uart_out, "TD");
        EXPECT_EQ(machine.cpu().priv, PrivMode::Supervisor);
        EXPECT_GT(machine.stats().guest_insns, 0ULL);
    }
}

TEST(MachineElfTest, HtifFailureCodeAndMaxInsnsTermination) {
    TempElfFile fail_elf("htif_fail");
    {
        std::vector<uint8_t> code;
        emit_load_u32_addr(code, 11, static_cast<uint32_t>(kTohostAddr));
        push_u32(code, encode_addi((5 << 1) | 1, 0, 12));  // exit code 5
        push_u32(code, encode_sd(0, 12, 11));
        push_u32(code, encode_jal(0, 0));
        write_rv64_elf(fail_elf.path, kDramBase, kDramBase, kDramBase, code, 0x2000, kTohostAddr);
    }

    for (const auto mode : {MachineConfig::ExecMode::IrInterp, MachineConfig::ExecMode::Jit}) {
        MachineConfig cfg;
        cfg.kernel_path = fail_elf.path.string();
        cfg.ram_mb = 4;
        cfg.exec_mode = mode;
        cfg.enable_htif = true;
        cfg.enable_stdin = false;

        Machine machine(cfg);
        EXPECT_EQ(machine.run(), 5);
    }

    TempElfFile spin_elf("max_insns");
    {
        std::vector<uint8_t> code;
        push_u32(code, encode_addi(1, 10, 10));
        push_u32(code, encode_jal(-4, 0));  // loop forever
        write_rv64_elf(spin_elf.path, kDramBase, kDramBase, kDramBase, code);
    }

    for (const auto mode : {MachineConfig::ExecMode::IrInterp, MachineConfig::ExecMode::Jit}) {
        MachineConfig cfg;
        cfg.kernel_path = spin_elf.path.string();
        cfg.ram_mb = 4;
        cfg.exec_mode = mode;
        cfg.enable_htif = false;
        cfg.enable_stdin = false;
        cfg.max_insns = 150;

        Machine machine(cfg);
        EXPECT_EQ(machine.run(), 0);
        EXPECT_GE(machine.stats().guest_insns, 150ULL);
        EXPECT_LE(machine.stats().guest_insns, 300ULL);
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
        push_u32(m_code, encode_addi(512, 0, 5));
        push_u32(m_code, encode_csrrw(0, prism::csr::kMideleg, 5));
        // stvec = kSTrapVec
        emit_load_u32_addr(m_code, 5, static_cast<uint32_t>(kSTrapVec));
        push_u32(m_code, encode_csrrw(0, prism::csr::kStvec, 5));
        // sie = (1 << 9) = 512 (SEIE)
        push_u32(m_code, encode_addi(512, 0, 5));
        push_u32(m_code, encode_csrrw(0, prism::csr::kSie, 5));
        // mstatus.MPP = Supervisor (1 << 11)
        push_u32(m_code, encode_addi(1, 0, 5));
        push_u32(m_code, encode_slli(11, 5, 5));
        push_u32(m_code, encode_csrrw(0, prism::csr::kMstatus, 5));
        // mepc = kSModeEntry; mret
        emit_load_u32_addr(m_code, 5, static_cast<uint32_t>(kSModeEntry));
        push_u32(m_code, encode_csrrw(0, prism::csr::kMepc, 5));
        push_u32(m_code, encode_mret());
        ASSERT_LE(m_code.size(), 0x80U);
        write_prog(kDramBase, m_code);
    }

    {
        std::vector<uint8_t> s_code;
        // Enable PLIC priority[10] = 1 at 0x0C00_0028
        push_u32(s_code, encode_lui(static_cast<uint32_t>(kPlicBase >> 12), 14));
        push_u32(s_code, encode_addi(1, 0, 5));
        push_u32(s_code, encode_sw(0x28, 5, 14));
        // Enable PLIC S-mode enable bit 10 at 0x0C00_2080
        push_u32(s_code, encode_lui(static_cast<uint32_t>((kPlicBase + 0x2000ULL) >> 12), 15));
        push_u32(s_code, encode_addi(1 << 10, 0, 5));
        push_u32(s_code, encode_sw(0x80, 5, 15));
        // S-mode threshold = 0 at 0x0C20_1000
        push_u32(s_code, encode_lui(static_cast<uint32_t>((kPlicBase + 0x201000ULL) >> 12), 16));
        push_u32(s_code, encode_sw(0, 0, 16));
        // Enable UART0 IER.RX (bit 0 = 1) at 0x1000_0001
        push_u32(s_code, encode_lui(static_cast<uint32_t>(kUartBase >> 12), 10));
        push_u32(s_code, encode_addi(1, 0, 5));
        push_u32(s_code, encode_sb(1, 5, 10));
        // Wait for interrupt (`while (x20 == 0) wfi;`)
        push_u32(s_code, encode_addi(0, 0, 20));
        push_u32(s_code, encode_csrrsi(0, prism::csr::kSstatus, 1U << 1));
        push_u32(s_code, encode_b(12, 0, 20, 1U, 0x63U));  // bne x20, x0, +12 (skip wfi+j)
        push_u32(s_code, encode_wfi());
        push_u32(s_code, encode_jal(-8, 0));
        // Exit via tohost = 1
        emit_load_u32_addr(s_code, 11, static_cast<uint32_t>(kTohostAddr));
        push_u32(s_code, encode_addi(1, 0, 12));
        push_u32(s_code, encode_sd(0, 12, 11));
        push_u32(s_code, encode_jal(0, 0));
        ASSERT_LE(s_code.size(), 0x80U);
        write_prog(kSModeEntry, s_code);
    }

    {
        std::vector<uint8_t> trap_code;
        // Claim PLIC S-mode IRQ at 0x0C20_1004
        push_u32(trap_code, encode_lui(static_cast<uint32_t>((kPlicBase + 0x201000ULL) >> 12), 16));
        push_u32(trap_code, encode_lw(4, 16, 6));  // x6 = irq (10)
        // Read UART RBR and echo to THR
        push_u32(trap_code, encode_lui(static_cast<uint32_t>(kUartBase >> 12), 10));
        push_u32(trap_code, encode_lbu(0, 10, 7));
        push_u32(trap_code, encode_sb(0, 7, 10));
        // Complete PLIC IRQ
        push_u32(trap_code, encode_sw(4, 6, 16));
        push_u32(trap_code, encode_addi(1, 0, 20));
        push_u32(trap_code, encode_sret());
        write_prog(kSTrapVec, trap_code);
    }

    write_rv64_elf(elf_file.path, kDramBase, kDramBase, kDramBase, image, 0x2000, kTohostAddr);

    for (const auto mode : {MachineConfig::ExecMode::IrInterp, MachineConfig::ExecMode::Jit}) {
        std::string uart_out;
        MachineConfig cfg;
        cfg.kernel_path = elf_file.path.string();
        cfg.ram_mb = 4;
        cfg.exec_mode = mode;
        cfg.enable_htif = true;
        cfg.enable_stdin = false;
        cfg.uart_tx_callback = [&uart_out](uint8_t b) { uart_out.push_back(static_cast<char>(b)); };

        Machine machine(cfg);
        // Inject byte into UART RX FIFO before starting run(); once guest enables
        // IER.RX + PLIC + SIE, SEIP fires immediately.
        machine.uart().push_rx_byte('Z');
        EXPECT_EQ(machine.run(), 0);
        EXPECT_EQ(uart_out, "Z");
        uint64_t tohost_val = 0;
        ASSERT_TRUE(machine.bus().read_phys(kTohostAddr, 8, tohost_val));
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
        emit_load_u32_addr(m_code, 14, static_cast<uint32_t>(kRootPtAddr));
        push_u32(m_code, encode_addi(0xCF, 0, 5));
        push_u32(m_code, encode_sd(0, 5, 14));
        emit_load_u64_const(m_code, 5, ((kDramBase >> 12) << 10) | 0xEFULL);
        push_u32(m_code, encode_sd(16, 5, 14));  // index 2 * 8 = 16

        // satp = (8ULL << 60) | (kRootPtAddr >> 12)
        emit_load_u64_const(m_code, 5, (8ULL << 60) | (kRootPtAddr >> 12));
        push_u32(m_code, encode_csrrw(0, prism::csr::kSatp, 5));

        // mstatus.MPP = Supervisor (1 << 11)
        push_u32(m_code, encode_addi(1, 0, 5));
        push_u32(m_code, encode_slli(11, 5, 5));
        push_u32(m_code, encode_csrrw(0, prism::csr::kMstatus, 5));

        emit_load_u32_addr(m_code, 5, static_cast<uint32_t>(kSModeEntry));
        push_u32(m_code, encode_csrrw(0, prism::csr::kMepc, 5));
        push_u32(m_code, encode_mret());

        ASSERT_LE(m_code.size(), 0x80U);
        write_prog(kDramBase, m_code);
    }

    // S-mode main under Sv39: `sfence.vma`, call target ('1'), patch + `fence.i` + call ('2'),
    // patch without `fence.i` + call ('3'), exit via `tohost = 1`.
    {
        std::vector<uint8_t> s_code;
        push_u32(s_code, encode_sfence_vma());
        push_u32(s_code, encode_lui(static_cast<uint32_t>(kUartBase >> 12), 10));
        emit_load_u32_addr(s_code, 15, static_cast<uint32_t>(kTargetFn));

        push_u32(s_code, encode_jalr(0, 15, 1));  // writes '1'

        emit_load_u64_const(s_code, 13, encode_addi('2', 0, 12));
        push_u32(s_code, encode_sw(0, 13, 15));
        push_u32(s_code, encode_fence_i());
        push_u32(s_code, encode_jalr(0, 15, 1));  // writes '2'

        emit_load_u64_const(s_code, 13, encode_addi('3', 0, 12));
        push_u32(s_code, encode_sw(0, 13, 15));   // SMC without fence.i
        push_u32(s_code, encode_jalr(0, 15, 1));  // writes '3'

        emit_load_u32_addr(s_code, 11, static_cast<uint32_t>(kTohostAddr));
        push_u32(s_code, encode_addi(1, 0, 12));
        push_u32(s_code, encode_sd(0, 12, 11));
        push_u32(s_code, encode_jal(0, 0));

        ASSERT_LE(s_code.size(), 0x180U);
        write_prog(kSModeEntry, s_code);
    }

    // Target function at `0x8000_0200`: `addi x12, x0, '1'; sb x12, 0(x10); ret`.
    {
        std::vector<uint8_t> fn_code;
        push_u32(fn_code, encode_addi('1', 0, 12));
        push_u32(fn_code, encode_sb(0, 12, 10));
        push_u32(fn_code, encode_jalr(0, 1, 0));
        write_prog(kTargetFn, fn_code);
    }

    write_rv64_elf(elf_file.path, kDramBase, kDramBase, kDramBase, image, 0x5000, kTohostAddr);

    for (const auto mode : {MachineConfig::ExecMode::IrInterp, MachineConfig::ExecMode::Jit}) {
        std::string uart_out;
        MachineConfig cfg;
        cfg.kernel_path = elf_file.path.string();
        cfg.ram_mb = 4;
        cfg.exec_mode = mode;
        cfg.enable_htif = true;
        cfg.enable_stdin = false;
        cfg.uart_tx_callback = [&uart_out](uint8_t b) { uart_out.push_back(static_cast<char>(b)); };

        Machine machine(cfg);
        EXPECT_EQ(machine.run(), 0);
        EXPECT_EQ(uart_out, "123");
        if (mode == MachineConfig::ExecMode::Jit) {
            EXPECT_GE(machine.stats().code_cache_flushes, 2ULL);
        }
    }
}

TEST(MachineElfTest, FenceIWithoutSmcPreservesCodeCacheAndTracksTlbHits) {
    TempElfFile elf_file("fence_i_tlb_hits");

    constexpr Addr kDataAddr = kDramBase + 0x2000ULL;
    std::vector<uint8_t> code;
    // x10 = kDataAddr, x11 = 64 (loop count), x12 = 0 (sum)
    emit_load_u32_addr(code, 10, static_cast<uint32_t>(kDataAddr));
    push_u32(code, encode_addi(64, 0, 11));
    push_u32(code, encode_addi(0, 0, 12));

    // loop: sd x11, 0(x10); lw x13, 0(x10); addw x12, x12, x13; fence.i; addi x11, x11, -1;
    //       bne x11, x0, loop
    const size_t loop_off = code.size();
    push_u32(code, encode_sd(0, 11, 10));
    push_u32(code, encode_lw(0, 10, 13));
    // addw x12, x12, x13 -> funct7=0, rs2=13, rs1=12, funct3=0, rd=12, opcode=0x3B
    push_u32(code, (13U << 20) | (12U << 15) | (12U << 7) | 0x3BU);
    push_u32(code, encode_fence_i());
    push_u32(code, encode_addi(-1, 11, 11));
    // bne x11, x0, loop (funct3 = 1)
    const int32_t loop_rel = static_cast<int32_t>(loop_off) - static_cast<int32_t>(code.size());
    push_u32(code, encode_b(loop_rel, 0, 11, 1U, 0x63U));

    // Write sum into kDataAddr + 8, then tohost = 1.
    push_u32(code, encode_sd(8, 12, 10));
    emit_load_u32_addr(code, 14, static_cast<uint32_t>(kTohostAddr));
    push_u32(code, encode_addi(1, 0, 15));
    push_u32(code, encode_sd(0, 15, 14));
    push_u32(code, encode_jal(0, 0));

    write_rv64_elf(elf_file.path, kDramBase, kDramBase, kDramBase, code, 0x4000, kTohostAddr);

    MachineConfig cfg;
    cfg.kernel_path = elf_file.path.string();
    cfg.ram_mb = 4;
    cfg.exec_mode = MachineConfig::ExecMode::Jit;
    cfg.enable_htif = true;
    cfg.enable_stdin = false;

    Machine machine(cfg);
    EXPECT_EQ(machine.run(), 0);

    uint64_t sum = 0;
    ASSERT_TRUE(machine.bus().read_phys(kDataAddr + 8ULL, 8, sum));
    EXPECT_EQ(sum, 64ULL * 65ULL / 2ULL);
    EXPECT_EQ(machine.stats().code_cache_flushes, 0ULL);
    EXPECT_GE(machine.stats().tlb_hits, 100ULL);
    EXPECT_GT(machine.stats().tlb_hit_rate(), 0.90);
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

    void close_stdin() { ::close(STDIN_FILENO); }

    bool redirect_to_open_pipe() {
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
        push_u32(code, encode_wfi());
        push_u32(code, encode_jal(-4, 0));
        write_rv64_elf(closed_from_start_elf.path, kDramBase, kDramBase, kDramBase, code);
    }

    TempElfFile closed_before_wfi_elf("wfi_closed_stdin_uart");
    {
        std::vector<uint8_t> code;
        push_u32(code, encode_lui(static_cast<uint32_t>(kUartBase >> 12), 10));
        push_u32(code, encode_addi('W', 0, 12));
        push_u32(code, encode_sb(0, 12, 10));
        push_u32(code, encode_wfi());
        push_u32(code, encode_jal(-4, 0));
        write_rv64_elf(closed_before_wfi_elf.path, kDramBase, kDramBase, kDramBase, code);
    }

    for (const auto mode : {MachineConfig::ExecMode::IrInterp, MachineConfig::ExecMode::Jit}) {
        {
            MachineConfig cfg;
            cfg.kernel_path = closed_from_start_elf.path.string();
            cfg.ram_mb = 4;
            cfg.exec_mode = mode;
            cfg.enable_htif = false;
            cfg.enable_stdin = true;

            Machine machine(cfg);
            ScopedStdinRedirect stdin_guard;
            stdin_guard.close_stdin();
            EXPECT_EQ(machine.run(), 0);
            EXPECT_LE(machine.stats().guest_insns, 16ULL);
        }

        {
            ScopedStdinRedirect stdin_guard;
            ASSERT_TRUE(stdin_guard.redirect_to_open_pipe());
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
                    stdin_guard.close_stdin();
                }
            };

            Machine machine(cfg);
            EXPECT_EQ(machine.run(), 0);
            EXPECT_TRUE(closed);
            EXPECT_LE(machine.stats().guest_insns, 16ULL);
        }
    }
}

TEST(MachineElfTest, DirectUnchainedAtMaxInsnsDoesNotSpeculativelyFaultNextPc) {
    TempElfFile elf_file("direct_unchained_max_insns");
    std::vector<uint8_t> code;
    // Two-instruction TB ending in `jal x0, -8`, targeting unmapped `0x7FFF_FFFC`
    // right when `max_insns = 2` expires (`exec_budget == 0`).
    push_u32(code, encode_addi(42, 0, 10));
    push_u32(code, encode_jal(-8, 0));
    write_rv64_elf(elf_file.path, kDramBase, kDramBase, kDramBase, code);

    for (const auto mode : {MachineConfig::ExecMode::IrInterp, MachineConfig::ExecMode::Jit}) {
        MachineConfig cfg;
        cfg.kernel_path = elf_file.path.string();
        cfg.ram_mb = 4;
        cfg.exec_mode = mode;
        cfg.enable_htif = false;
        cfg.enable_stdin = false;
        cfg.max_insns = 2;

        Machine machine(cfg);
        EXPECT_EQ(machine.run(), 0);
        EXPECT_EQ(machine.stats().guest_insns, 2ULL);
        EXPECT_EQ(machine.cpu().gpr[10], 42ULL);
        EXPECT_EQ(machine.cpu().pc, kDramBase - 4ULL);
        EXPECT_EQ(machine.csrs().mepc(), 0ULL);
        const auto mcause = machine.csrs().read(prism::csr::kMcause, machine.cpu());
        ASSERT_TRUE(mcause.ok);
        EXPECT_EQ(mcause.value, 0ULL);
    }
}

}  // namespace
