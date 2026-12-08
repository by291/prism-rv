// =============================================================================
// tests/unit/test_smp.cpp — Multi-Hart SMP Integration & Coherence Tests
// =============================================================================

#include <gtest/gtest.h>

#include <unistd.h>

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <elfio/elfio.hpp>

#include "core/cpu_state.hpp"
#include "core/csr.hpp"
#include "core/status.hpp"
#include "core/types.hpp"
#include "devices/clint.hpp"
#include "devices/plic.hpp"
#include "devices/sifive_test.hpp"
#include "devices/uart16550.hpp"
#include "jit/jit_target.hpp"
#include "machine/machine.hpp"
#include "mmu/address_space.hpp"

namespace {

using prism::Addr;
using prism::ErrorCode;
using prism::Machine;
using prism::MachineConfig;
using prism::RegIdx;

constexpr Addr kCodeBase = 0x8000'0000ULL;
constexpr Addr kHotCodePage = 0x8000'1000ULL;
constexpr Addr kDataBase = 0x8000'2000ULL;

// -----------------------------------------------------------------------------
// Compact RV64IA Instruction Encoders for Freestanding SMP Guest Tests
// -----------------------------------------------------------------------------

constexpr uint32_t EncodeR(uint32_t funct7, RegIdx rs2, RegIdx rs1, uint32_t funct3, RegIdx rd,
                           uint32_t opcode) {
  return ((funct7 & 0x7FU) << 25) | (uint32_t{rs2 & 0x1FU} << 20) | (uint32_t{rs1 & 0x1FU} << 15) |
         ((funct3 & 0x7U) << 12) | (uint32_t{rd & 0x1FU} << 7) | (opcode & 0x7FU);
}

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

constexpr uint32_t EncodeAmo(uint32_t funct5, bool aq, bool rl, RegIdx rs2, RegIdx rs1,
                             uint32_t funct3, RegIdx rd) {
  const uint32_t funct7 = ((funct5 & 0x1FU) << 2) | (aq ? 2U : 0U) | (rl ? 1U : 0U);
  return EncodeR(funct7, rs2, rs1, funct3, rd, 0x2FU);
}

constexpr uint32_t EncodeAdd(RegIdx rd, RegIdx rs1, RegIdx rs2) {
  return EncodeR(0x00U, rs2, rs1, 0U, rd, 0x33U);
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
constexpr uint32_t EncodeLbu(int32_t imm12, RegIdx rs1, RegIdx rd) {
  return EncodeI(imm12, rs1, 4U, rd, 0x03U);
}
constexpr uint32_t EncodeSb(int32_t imm12, RegIdx rs2, RegIdx rs1) {
  return EncodeS(imm12, rs2, rs1, 0U, 0x23U);
}
constexpr uint32_t EncodeLd(int32_t imm12, RegIdx rs1, RegIdx rd) {
  return EncodeI(imm12, rs1, 3U, rd, 0x03U);
}
constexpr uint32_t EncodeSw(int32_t imm12, RegIdx rs2, RegIdx rs1) {
  return EncodeS(imm12, rs2, rs1, 2U, 0x23U);
}
constexpr uint32_t EncodeSd(int32_t imm12, RegIdx rs2, RegIdx rs1) {
  return EncodeS(imm12, rs2, rs1, 3U, 0x23U);
}
constexpr uint32_t EncodeBeq(int32_t imm13, RegIdx rs2, RegIdx rs1) {
  return EncodeB(imm13, rs2, rs1, 0U, 0x63U);
}
constexpr uint32_t EncodeBne(int32_t imm13, RegIdx rs2, RegIdx rs1) {
  return EncodeB(imm13, rs2, rs1, 1U, 0x63U);
}
constexpr uint32_t EncodeJal(int32_t imm21, RegIdx rd) {
  return EncodeJ(imm21, rd, 0x6FU);
}
constexpr uint32_t EncodeJalr(int32_t imm12, RegIdx rs1, RegIdx rd) {
  return EncodeI(imm12, rs1, 0U, rd, 0x67U);
}
constexpr uint32_t EncodeCsrrw(RegIdx rd, uint16_t csr, RegIdx rs1) {
  return EncodeI(static_cast<int32_t>(csr), rs1, 1U, rd, 0x73U);
}
constexpr uint32_t EncodeCsrrs(RegIdx rd, uint16_t csr, RegIdx rs1) {
  return EncodeI(static_cast<int32_t>(csr), rs1, 2U, rd, 0x73U);
}
constexpr uint32_t EncodeCsrrc(RegIdx rd, uint16_t csr, RegIdx rs1) {
  return EncodeI(static_cast<int32_t>(csr), rs1, 3U, rd, 0x73U);
}
constexpr uint32_t EncodeFenceRwRw() {
  return 0x0330'000FU;  // fence rw, rw
}
constexpr uint32_t EncodeWfi() {
  return 0x1050'0073U;
}
constexpr uint32_t EncodeMret() {
  return 0x3020'0073U;
}
constexpr uint32_t EncodeNop() {
  return 0x0000'0013U;
}

// Emits a `lui + addi` sequence to materialize a 32-bit zero-extended address
// (`addr < 0x8000'0000` or sign-extended high bit handled via `srli`/`slli`).
// For `0x8000'xxxx` (bit 31 set, which `lui` sign-extends to `0xFFFF'FFFF'8000'xxxx`),
// clear upper 32 bits with `slli rd, rd, 32; srli rd, rd, 32`.
void EmitLoadAddr32(std::vector<uint32_t>& code, RegIdx rd, uint32_t addr) {
  const int32_t lo12 = static_cast<int32_t>(addr << 20) >> 20;
  const uint32_t hi20 = (addr - static_cast<uint32_t>(lo12)) >> 12;
  code.push_back(EncodeLui(hi20, rd));
  if (lo12 != 0) {
    code.push_back(EncodeAddi(lo12, rd, rd));
  }
  if ((addr & 0x8000'0000U) != 0U) {
    code.push_back(EncodeSlli(32U, rd, rd));
    code.push_back(EncodeI(32, rd, 5U, rd, 0x13U));  // srli rd, rd, 32
  }
}

void EmitSifivePoweroffPass(std::vector<uint32_t>& code, RegIdx tmp_addr, RegIdx tmp_val) {
  // `SifiveTest::kBaseAddr = 0x0010'0000`, `kFinisherPass = 0x5555`.
  code.push_back(EncodeLui(static_cast<uint32_t>(prism::SifiveTest::kBaseAddr >> 12), tmp_addr));
  code.push_back(EncodeLui(0x5U, tmp_val));
  code.push_back(EncodeAddi(0x555, tmp_val, tmp_val));
  code.push_back(EncodeSw(0, tmp_val, tmp_addr));
  code.push_back(EncodeJal(0, 0));  // Fallback spin until shutdown completes.
}

class TempElfFile {
 public:
  TempElfFile(const std::string& tag, Addr entry_pc,
              const std::vector<std::pair<Addr, std::vector<uint32_t>>>& segments) {
    const auto dir = std::filesystem::temp_directory_path();
    path_ = (dir / ("prism_smp_test_" + tag + "_" + std::to_string(::getpid()) + ".elf")).string();

    ELFIO::elfio writer;
    writer.create(ELFIO::ELFCLASS64, ELFIO::ELFDATA2LSB);
    writer.set_os_abi(ELFIO::ELFOSABI_NONE);
    writer.set_type(ELFIO::ET_EXEC);
    writer.set_machine(ELFIO::EM_RISCV);
    writer.set_entry(entry_pc);

    size_t idx = 0;
    for (const auto& [vaddr, insns] : segments) {
      ELFIO::section* sec = writer.sections.add(".text" + std::to_string(idx++));
      sec->set_type(ELFIO::SHT_PROGBITS);
      sec->set_flags(ELFIO::SHF_ALLOC | ELFIO::SHF_EXECINSTR);
      sec->set_addr_align(4);
      sec->set_address(vaddr);
      sec->set_data(reinterpret_cast<const char*>(insns.data()),
                    static_cast<ELFIO::Elf_Word>(insns.size() * sizeof(uint32_t)));

      ELFIO::segment* seg = writer.segments.add();
      seg->set_type(ELFIO::PT_LOAD);
      seg->set_flags(ELFIO::PF_R | ELFIO::PF_W | ELFIO::PF_X);
      seg->set_align(4096);
      seg->set_virtual_address(vaddr);
      seg->set_physical_address(vaddr);
      seg->add_section_index(sec->get_index(), sec->get_addr_align());
    }

    EXPECT_TRUE(writer.save(path_));
  }

  ~TempElfFile() {
    std::error_code ec;
    std::filesystem::remove(path_, ec);
  }

  const std::string& Path() const noexcept { return path_; }

 private:
  std::string path_;
};

TEST(SmpTest, ConfigValidationRejectsOutOfRangeHarts) {
  std::vector<uint32_t> minimal_code;
  EmitSifivePoweroffPass(minimal_code, 5, 6);
  TempElfFile elf("validate", kCodeBase, {{kCodeBase, minimal_code}});

  // `--smp 0` must fail with `INVALID_ARGUMENT`.
  {
    MachineConfig cfg{};
    cfg.kernel_path = elf.Path();
    cfg.ram_mb = 4;
    cfg.num_harts = 0;
    cfg.enable_stdin = false;
    auto res = Machine::Create(cfg);
    ASSERT_FALSE(res.IsOk());
    EXPECT_EQ(res.GetStatus().Code(), ErrorCode::INVALID_ARGUMENT);
  }

  // `--smp 9` (exceeds `Clint::kMaxHarts == 8`) must fail with `INVALID_ARGUMENT`.
  {
    MachineConfig cfg{};
    cfg.kernel_path = elf.Path();
    cfg.ram_mb = 4;
    cfg.num_harts = 9;
    cfg.enable_stdin = false;
    auto res = Machine::Create(cfg);
    ASSERT_FALSE(res.IsOk());
    EXPECT_EQ(res.GetStatus().Code(), ErrorCode::INVALID_ARGUMENT);
  }
}

class SmpModeTest : public ::testing::TestWithParam<MachineConfig::ExecMode> {
 protected:
  void SetUp() override {
    if (GetParam() == MachineConfig::ExecMode::JIT && !prism::HostHasJitBackend()) {
      GTEST_SKIP() << "Host JIT backend not yet implemented for this architecture";
    }
  }
};

TEST_P(SmpModeTest, FourHartAtomicContentionExactness) {
  constexpr uint32_t kNumHarts = 4U;
  constexpr int32_t kItersPerHart = 2000;

  // Register plan:
  //   x8  (s0) = kDataBase (`0x8000'2000`)
  //   x9  (s1) = remaining iterations
  //   x5  (t0) = constant 1
  //   x6  (t1) = scratch pointer
  //   x7  (t2) = scratch value
  //   x28 (t3) = scratch value
  //   x29 (t4) = constant 4
  std::vector<uint32_t> code;
  EmitLoadAddr32(code, 8, static_cast<uint32_t>(kDataBase));
  code.push_back(EncodeAddi(kItersPerHart, 0, 9));  // s1 = 2000
  code.push_back(EncodeAddi(1, 0, 5));              // t0 = 1

  const size_t loop_top_idx = code.size();

  // 1. `amoadd.d.aqrl x0, t0, (s0)` -> `amoadd_counter += 1`
  code.push_back(EncodeAmo(0x00U, true, true, 5, 8, 3U, 0));

  // 2. `amoswap.w.aq` spinlock at `s0 + 8` protecting non-atomic `locked_counter` at `s0 + 16`.
  code.push_back(EncodeAddi(8, 8, 6));                         // t1 = s0 + 8
  const size_t lock_loop_idx = code.size();
  code.push_back(EncodeAmo(0x01U, true, false, 5, 6, 2U, 7));  // amoswap.w.aq t2, t0, (t1)
  code.push_back(EncodeBne(static_cast<int32_t>((lock_loop_idx - code.size()) * 4), 0, 7));
  code.push_back(EncodeLd(16, 8, 28));                         // ld t3, 16(s0)
  code.push_back(EncodeAddi(1, 28, 28));                       // addi t3, t3, 1
  code.push_back(EncodeSd(16, 28, 8));                         // sd t3, 16(s0)
  code.push_back(EncodeAmo(0x01U, false, true, 0, 6, 2U, 0));  // amoswap.w.rl x0, x0, (t1)

  // 3. `lr.d.aq` / `sc.d.rl` CAS increment on `lrsc_counter` at `s0 + 24`.
  code.push_back(EncodeAddi(24, 8, 6));                         // t1 = s0 + 24
  const size_t lrsc_loop_idx = code.size();
  code.push_back(EncodeAmo(0x02U, true, false, 0, 6, 3U, 7));   // lr.d.aq t2, (t1)
  code.push_back(EncodeAddi(1, 7, 7));                          // addi t2, t2, 1
  code.push_back(EncodeAmo(0x03U, false, true, 7, 6, 3U, 28));  // sc.d.rl t3, t2, (t1)
  code.push_back(EncodeBne(static_cast<int32_t>((lrsc_loop_idx - code.size()) * 4), 0, 28));

  // Loop decrement & branch back to `loop_top`.
  code.push_back(EncodeAddi(-1, 9, 9));
  code.push_back(EncodeBne(static_cast<int32_t>((loop_top_idx - code.size()) * 4), 0, 9));

  // Signal completion: `done_harts` at `s0 + 32`.
  code.push_back(EncodeAddi(32, 8, 6));
  code.push_back(EncodeAmo(0x00U, true, true, 5, 6, 3U, 0));

  // Workers park cleanly; Hart 0 waits for all 4 harts and powers off via SiFive Test.
  code.push_back(EncodeCsrrs(7, prism::csr::kMhartid, 0));
  const size_t bne_worker_idx = code.size();
  code.push_back(0);  // Patched below: `bne t2, x0, worker_halt`

  const size_t wait_all_idx = code.size();
  code.push_back(EncodeLd(32, 8, 28));
  code.push_back(EncodeAddi(static_cast<int32_t>(kNumHarts), 0, 29));
  code.push_back(EncodeBne(static_cast<int32_t>((wait_all_idx - code.size()) * 4), 29, 28));
  code.push_back(EncodeFenceRwRw());
  EmitSifivePoweroffPass(code, 30, 31);

  const size_t worker_halt_idx = code.size();
  code.push_back(EncodeWfi());
  code.push_back(EncodeJal(-4, 0));

  code[bne_worker_idx] =
      EncodeBne(static_cast<int32_t>((worker_halt_idx - bne_worker_idx) * 4), 0, 7);

  const std::string tag =
      (GetParam() == MachineConfig::ExecMode::JIT) ? "atomic_jit" : "atomic_interp";
  TempElfFile elf(tag, kCodeBase, {{kCodeBase, code}});

  MachineConfig cfg{};
  cfg.kernel_path = elf.Path();
  cfg.ram_mb = 4;
  cfg.num_harts = kNumHarts;
  cfg.exec_mode = GetParam();
  cfg.enable_stdin = false;

  auto machine_res = Machine::Create(cfg);
  ASSERT_TRUE(machine_res.IsOk()) << machine_res.GetStatus().Message();
  auto machine = std::move(machine_res).Value();
  ASSERT_EQ(machine->HartCount(), kNumHarts);

  auto rc = machine->Run();
  ASSERT_TRUE(rc.IsOk()) << rc.GetStatus().Message();
  EXPECT_EQ(rc.Value(), 0);

  constexpr uint64_t kExpected = static_cast<uint64_t>(kNumHarts) * kItersPerHart;
  uint64_t amoadd_val = 0;
  uint64_t locked_val = 0;
  uint64_t lrsc_val = 0;
  uint64_t done_val = 0;
  ASSERT_TRUE(machine->Bus().ReadPhys(kDataBase + 0ULL, 8, amoadd_val));
  ASSERT_TRUE(machine->Bus().ReadPhys(kDataBase + 16ULL, 8, locked_val));
  ASSERT_TRUE(machine->Bus().ReadPhys(kDataBase + 24ULL, 8, lrsc_val));
  ASSERT_TRUE(machine->Bus().ReadPhys(kDataBase + 32ULL, 8, done_val));

  EXPECT_EQ(amoadd_val, kExpected);
  EXPECT_EQ(locked_val, kExpected);
  EXPECT_EQ(lrsc_val, kExpected);
  EXPECT_EQ(done_val, kNumHarts);
}

TEST_P(SmpModeTest, ThreeHartClintIpiWakesWfiHarts) {
  constexpr uint32_t kNumHarts = 3U;

  // Register plan:
  //   x8  (s0) = kDataBase (`0x8000'2000`: +0 ready_harts, +8 woken_harts)
  //   x9  (s1) = mhartid
  //   x5  (t0) = constant 1
  //   x6  (t1) = constant 8 (MIE / MSIE bit)
  std::vector<uint32_t> code;
  EmitLoadAddr32(code, 8, static_cast<uint32_t>(kDataBase));
  code.push_back(EncodeCsrrs(9, prism::csr::kMhartid, 0));
  code.push_back(EncodeAddi(1, 0, 5));
  code.push_back(EncodeAddi(8, 0, 6));

  const size_t beq_hart0_idx = code.size();
  code.push_back(0);  // Patched below: `beq s1, x0, hart0_main`

  // Worker path (Harts 1 & 2): install `mtvec` = `trap_handler`, enable MSIE & MIE,
  // publish readiness, and sleep in `wfi` until Hart 0 sends CLINT `msip`.
  const size_t patch_mtvec_idx = code.size();
  // Reserve 4 instructions for `EmitLoadAddr32(code, 7, trap_handler_pc)` (bit 31 set).
  code.resize(code.size() + 4U, EncodeNop());
  code.push_back(EncodeCsrrw(0, prism::csr::kMtvec, 7));
  code.push_back(EncodeCsrrs(0, prism::csr::kMie, 6));
  code.push_back(EncodeCsrrs(0, prism::csr::kMstatus, 6));
  code.push_back(EncodeAmo(0x00U, true, true, 5, 8, 3U, 0));  // ready_harts += 1

  const size_t worker_wfi_idx = code.size();
  code.push_back(EncodeWfi());
  code.push_back(EncodeJal(static_cast<int32_t>((worker_wfi_idx - code.size()) * 4), 0));

  // Trap handler (4-byte aligned): clear own `msip[mhartid]`, increment `woken_harts`,
  // mask `mie.MSIE`, and `mret`.
  const size_t trap_handler_idx = code.size();
  const uint32_t trap_handler_pc =
      static_cast<uint32_t>(kCodeBase + trap_handler_idx * sizeof(uint32_t));
  code.push_back(EncodeLui(static_cast<uint32_t>(prism::Clint::kBaseAddr >> 12), 28));
  code.push_back(EncodeSlli(2U, 9, 29));                // t4 = mhartid * 4
  code.push_back(EncodeAdd(28, 28, 29));                // t3 = CLINT + 4 * mhartid
  code.push_back(EncodeSw(0, 0, 28));                   // msip[mhartid] = 0
  code.push_back(EncodeAddi(8, 8, 30));                 // t5 = &woken_harts
  code.push_back(EncodeAmo(0x00U, true, true, 5, 30, 3U, 0));
  code.push_back(EncodeCsrrc(0, prism::csr::kMie, 6));  // disable MSIE after handling
  code.push_back(EncodeMret());

  // Hart 0 path: wait for 2 workers ready, send `msip[1]=1` and `msip[2]=1`,
  // wait for `woken_harts == 2`, then poweroff cleanly.
  const size_t hart0_main_idx = code.size();
  const size_t wait_ready_idx = code.size();
  code.push_back(EncodeLd(0, 8, 28));
  code.push_back(EncodeAddi(2, 0, 29));
  code.push_back(EncodeBne(static_cast<int32_t>((wait_ready_idx - code.size()) * 4), 29, 28));

  code.push_back(EncodeLui(static_cast<uint32_t>(prism::Clint::kBaseAddr >> 12), 28));
  code.push_back(EncodeSw(4, 5, 28));  // msip[1] = 1
  code.push_back(EncodeSw(8, 5, 28));  // msip[2] = 1

  const size_t wait_woken_idx = code.size();
  code.push_back(EncodeLd(8, 8, 28));
  code.push_back(EncodeAddi(2, 0, 29));
  code.push_back(EncodeBne(static_cast<int32_t>((wait_woken_idx - code.size()) * 4), 29, 28));
  EmitSifivePoweroffPass(code, 30, 31);

  // Patch forward branch and trap handler address.
  code[beq_hart0_idx] = EncodeBeq(static_cast<int32_t>((hart0_main_idx - beq_hart0_idx) * 4), 0, 9);
  std::vector<uint32_t> load_mtvec;
  EmitLoadAddr32(load_mtvec, 7, trap_handler_pc);
  ASSERT_LE(load_mtvec.size(), 4U);
  for (size_t i = 0; i < load_mtvec.size(); ++i) {
    code[patch_mtvec_idx + i] = load_mtvec[i];
  }

  const std::string tag = (GetParam() == MachineConfig::ExecMode::JIT) ? "ipi_jit" : "ipi_interp";
  TempElfFile elf(tag, kCodeBase, {{kCodeBase, code}});

  MachineConfig cfg{};
  cfg.kernel_path = elf.Path();
  cfg.ram_mb = 4;
  cfg.num_harts = kNumHarts;
  cfg.exec_mode = GetParam();
  cfg.enable_stdin = false;

  auto machine_res = Machine::Create(cfg);
  ASSERT_TRUE(machine_res.IsOk()) << machine_res.GetStatus().Message();
  auto machine = std::move(machine_res).Value();

  auto rc = machine->Run();
  ASSERT_TRUE(rc.IsOk()) << rc.GetStatus().Message();
  EXPECT_EQ(rc.Value(), 0);

  uint64_t ready_val = 0;
  uint64_t woken_val = 0;
  ASSERT_TRUE(machine->Bus().ReadPhys(kDataBase + 0ULL, 8, ready_val));
  ASSERT_TRUE(machine->Bus().ReadPhys(kDataBase + 8ULL, 8, woken_val));
  EXPECT_EQ(ready_val, 2ULL);
  EXPECT_EQ(woken_val, 2ULL);
}

INSTANTIATE_TEST_SUITE_P(SmpExecModes, SmpModeTest,
                         ::testing::Values(MachineConfig::ExecMode::JIT,
                                           MachineConfig::ExecMode::IR_INTERP));

TEST(SmpTest, CrossHartLiveSmcInvalidatesHotLoop) {
  if (!prism::HostHasJitBackend()) {
    GTEST_SKIP() << "Host JIT backend not yet implemented for this architecture";
  }

  // Proves wait-free Dekker remote `SoftTlbEntry::write_tag` shootdown +
  // per-hart cross-hart SMC invalidation WITHOUT any guest `fence.i`:
  //   1. Hart 0 first writes a dummy word into `kHotCodePage + 0xFF8` to warm
  //      its own `SoftTlbEntry::write_tag` for `kHotCodePage`, then signals
  //      `hart0_warmed = 1` (`kDataBase + 16`).
  //   2. Hart 1 waits for `hart0_warmed == 1`, jumps into `kHotCodePage`
  //      (which marks `kHotCodePage`, shoots down Hart 0's `write_tag`, sets
  //      `hart1_in_loop = 1` at `kDataBase + 0`, and spins on `jal x0, 0`).
  //   3. Hart 0 waits for `hart1_in_loop == 1`, then overwrites `kHotCodePage + 8`
  //      with a plain `sw` (`nop = 0x0000'0013`) and waits for `hart1_exited == 1`.
  //   4. Hart 1 invalidates its compiled loop TB, executes the patched `nop`,
  //      sets `hart1_exited = 1`, and Hart 0 powers off cleanly.
  std::vector<uint32_t> main_code;
  EmitLoadAddr32(main_code, 8, static_cast<uint32_t>(kDataBase));
  EmitLoadAddr32(main_code, 9, static_cast<uint32_t>(kHotCodePage));
  main_code.push_back(EncodeAddi(1, 0, 5));  // t0 = 1
  main_code.push_back(EncodeCsrrs(6, prism::csr::kMhartid, 0));

  const size_t bne_hart1_idx = main_code.size();
  main_code.push_back(0);  // Patched below: `bne t1, x0, hart1_entry`

  // Hart 0: warm SoftTLB `write_tag` on `kHotCodePage` (`+0x7F8` fits in 12-bit signed imm).
  main_code.push_back(EncodeSw(0x7F8, 0, 9));
  main_code.push_back(EncodeAddi(16, 8, 7));  // &hart0_warmed
  main_code.push_back(EncodeAmo(0x00U, true, true, 5, 7, 3U, 0));

  // Wait for Hart 1 to enter the hot compiled page.
  const size_t wait_in_loop_idx = main_code.size();
  main_code.push_back(EncodeLd(0, 8, 28));
  main_code.push_back(
      EncodeBeq(static_cast<int32_t>((wait_in_loop_idx - main_code.size()) * 4), 0, 28));

  // Overwrite Hart 1's `jal x0, 0` at `kHotCodePage + 8` with `nop` (`0x0000'0013`).
  main_code.push_back(EncodeAddi(0x13, 0, 29));
  main_code.push_back(EncodeSw(8, 29, 9));
  main_code.push_back(EncodeFenceRwRw());

  // Wait for Hart 1 to break out of the patched loop and set `hart1_exited == 1`.
  const size_t wait_exited_idx = main_code.size();
  main_code.push_back(EncodeLd(8, 8, 28));
  main_code.push_back(
      EncodeBeq(static_cast<int32_t>((wait_exited_idx - main_code.size()) * 4), 0, 28));
  EmitSifivePoweroffPass(main_code, 30, 31);

  // Hart 1: wait for Hart 0 to warm its SoftTLB, then jump to `kHotCodePage`.
  const size_t hart1_entry_idx = main_code.size();
  main_code.push_back(EncodeLd(16, 8, 28));
  main_code.push_back(
      EncodeBeq(static_cast<int32_t>((hart1_entry_idx - main_code.size()) * 4), 0, 28));
  main_code.push_back(EncodeJalr(0, 9, 0));

  main_code[bne_hart1_idx] =
      EncodeBne(static_cast<int32_t>((hart1_entry_idx - bne_hart1_idx) * 4), 0, 6);

  // Hot code page at `kHotCodePage`:
  //   +0x00: amoadd.d.aqrl x0, t0, (s0)   // hart1_in_loop = 1
  //   +0x04: fence rw, rw
  //   +0x08: jal x0, 0                    // patched to `nop` by Hart 0!
  //   +0x0C: addi t2, s0, 8               // &hart1_exited
  //   +0x10: amoadd.d.aqrl x0, t0, (t2)   // hart1_exited = 1
  //   +0x14: wfi
  //   +0x18: jal x0, -4
  std::vector<uint32_t> hot_page_code;
  hot_page_code.push_back(EncodeAmo(0x00U, true, true, 5, 8, 3U, 0));
  hot_page_code.push_back(EncodeFenceRwRw());
  hot_page_code.push_back(EncodeJal(0, 0));
  hot_page_code.push_back(EncodeAddi(8, 8, 7));
  hot_page_code.push_back(EncodeAmo(0x00U, true, true, 5, 7, 3U, 0));
  hot_page_code.push_back(EncodeWfi());
  hot_page_code.push_back(EncodeJal(-4, 0));

  TempElfFile elf("live_smc", kCodeBase, {{kCodeBase, main_code}, {kHotCodePage, hot_page_code}});

  MachineConfig cfg{};
  cfg.kernel_path = elf.Path();
  cfg.ram_mb = 4;
  cfg.num_harts = 2;
  cfg.exec_mode = MachineConfig::ExecMode::JIT;
  cfg.enable_stdin = false;

  auto machine_res = Machine::Create(cfg);
  ASSERT_TRUE(machine_res.IsOk()) << machine_res.GetStatus().Message();
  auto machine = std::move(machine_res).Value();

  auto rc = machine->Run();
  ASSERT_TRUE(rc.IsOk()) << rc.GetStatus().Message();
  EXPECT_EQ(rc.Value(), 0);

  uint64_t exited = 0;
  ASSERT_TRUE(machine->Bus().ReadPhys(kDataBase + 8ULL, 8, exited));
  EXPECT_EQ(exited, 1ULL);
}

TEST(SmpTest, Hart0WfiPollsStdinWhileSiblingHartRemainsActive) {
  // Regression test for review Important #4: Hart 0 sleeps in `WFI` waiting for
  // UART RX PLIC IRQ 10 while Hart 1 spins continuously (so `sleeping_harts_`
  // never reaches `num_harts`). Hart 0 must still poll `STDIN_FILENO` and wake.
  int pipe_fds[2] = {-1, -1};
  ASSERT_EQ(::pipe(pipe_fds), 0);
  const int saved_stdin = ::dup(STDIN_FILENO);
  ASSERT_GE(saved_stdin, 0);
  ASSERT_EQ(::dup2(pipe_fds[0], STDIN_FILENO), STDIN_FILENO);
  ::close(pipe_fds[0]);

  struct StdinRestoreGuard {
    int saved_fd;
    int write_fd;
    ~StdinRestoreGuard() {
      ::dup2(saved_fd, STDIN_FILENO);
      ::close(saved_fd);
      if (write_fd >= 0) {
        ::close(write_fd);
      }
    }
  } restore_guard{saved_stdin, pipe_fds[1]};

  std::vector<uint32_t> code;
  EmitLoadAddr32(code, 8, static_cast<uint32_t>(kDataBase));  // s0 = kDataBase
  code.push_back(EncodeCsrrs(9, prism::csr::kMhartid, 0));    // s1 = mhartid
  const size_t bne_hart1_idx = code.size();
  code.push_back(0);  // Patched below: `bne s1, x0, hart1_spin`

  // Hart 0: configure UART0 RX IRQ enable (`IER = 1`), PLIC priority/enable/threshold
  // for Hart 0 M-mode context 0, install `mtvec`, enable `mie.MEIE` + `mstatus.MIE`,
  // then park in `wfi`.
  code.push_back(EncodeLui(static_cast<uint32_t>(prism::Uart16550::kBaseAddr >> 12), 5));  // t0
  code.push_back(EncodeAddi(1, 0, 6));                                                     // t1 = 1
  code.push_back(EncodeSb(1, 6, 5));  // UART IER = 0x01 (RX ready IRQ)

  code.push_back(EncodeLui(static_cast<uint32_t>(prism::Plic::kBaseAddr >> 12), 7));  // t2 = PLIC
  code.push_back(EncodeSw(40, 6, 7));          // PLIC priority[10] = 1
  EmitLoadAddr32(code, 28, static_cast<uint32_t>(prism::Plic::kBaseAddr + 0x2000ULL));
  code.push_back(EncodeAddi(1 << 10, 0, 29));  // bit 10 = UART IRQ 10
  code.push_back(EncodeSw(0, 29, 28));         // PLIC enable[ctx 0] = (1 << 10)
  EmitLoadAddr32(code, 28, static_cast<uint32_t>(prism::Plic::kBaseAddr + 0x200000ULL));
  code.push_back(EncodeSw(0, 0, 28));          // PLIC threshold[ctx 0] = 0

  const size_t patch_mtvec_idx = code.size();
  code.resize(code.size() + 4U, EncodeNop());
  code.push_back(EncodeCsrrw(0, prism::csr::kMtvec, 28));
  code.push_back(EncodeSlli(11U, 6, 29));                // t4 = 1 << 11 (mie.MEIE)
  code.push_back(EncodeCsrrs(0, prism::csr::kMie, 29));  // mie |= MEIE
  code.push_back(EncodeAddi(8, 0, 29));                  // mstatus.MIE = bit 3
  code.push_back(EncodeCsrrs(0, prism::csr::kMstatus, 29));

  const size_t wfi_loop_idx = code.size();
  code.push_back(EncodeWfi());
  code.push_back(EncodeJal(static_cast<int32_t>((wfi_loop_idx - code.size()) * 4), 0));

  // Trap handler: read received byte from UART RBR (`t0 + 0`), store to `kDataBase`,
  // and trigger `SifiveTest` poweroff pass.
  const size_t trap_idx = code.size();
  const uint32_t trap_pc = static_cast<uint32_t>(kCodeBase + trap_idx * sizeof(uint32_t));
  code.push_back(EncodeLbu(0, 5, 29));  // t4 = UART RBR
  code.push_back(EncodeSd(0, 29, 8));   // *(uint64_t*)kDataBase = rx_byte
  EmitSifivePoweroffPass(code, 30, 31);

  // Hart 1: spin continuously so sibling hart stays active while Hart 0 sleeps.
  const size_t hart1_spin_idx = code.size();
  code.push_back(EncodeJal(0, 0));

  code[bne_hart1_idx] = EncodeBne(static_cast<int32_t>((hart1_spin_idx - bne_hart1_idx) * 4), 0, 9);
  std::vector<uint32_t> load_mtvec;
  EmitLoadAddr32(load_mtvec, 28, trap_pc);
  ASSERT_LE(load_mtvec.size(), 4U);
  for (size_t i = 0; i < load_mtvec.size(); ++i) {
    code[patch_mtvec_idx + i] = load_mtvec[i];
  }

  TempElfFile elf("wfi_stdin_smp", kCodeBase, {{kCodeBase, code}});

  MachineConfig cfg{};
  cfg.kernel_path = elf.Path();
  cfg.ram_mb = 4;
  cfg.num_harts = 2;
  cfg.exec_mode = prism::HostHasJitBackend() ? MachineConfig::ExecMode::JIT
                                             : MachineConfig::ExecMode::IR_INTERP;
  cfg.enable_stdin = true;

  auto machine_res = Machine::Create(cfg);
  ASSERT_TRUE(machine_res.IsOk()) << machine_res.GetStatus().Message();
  auto machine = std::move(machine_res).Value();

  std::thread feeder([write_fd = pipe_fds[1]]() {
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    const uint8_t ch = 'Z';
    const ssize_t written = ::write(write_fd, &ch, 1);
    (void)written;
  });

  auto rc = machine->Run();
  feeder.join();

  ASSERT_TRUE(rc.IsOk()) << rc.GetStatus().Message();
  EXPECT_EQ(rc.Value(), 0);

  uint64_t received = 0;
  ASSERT_TRUE(machine->Bus().ReadPhys(kDataBase, 8, received));
  EXPECT_EQ(received, static_cast<uint64_t>('Z'));
}

TEST(SmpTest, SharedTinyCodeCacheSafepointFlushWfiAndSmcStress) {
  if (!prism::HostHasJitBackend()) {
    GTEST_SKIP() << "Host JIT backend not available";
  }

  constexpr Addr kSmcPage = 0x8000'4000ULL;
  constexpr Addr kStressPagesBase = 0x8001'0000ULL;
  constexpr uint32_t kNumPages = 64U;
  constexpr uint32_t kBlocksPerPage = 16U;
  constexpr uint32_t kNumRounds = 3U;
  constexpr size_t kTinySharedCacheBytes = 64ULL * 1024ULL;

  // Build 64 contiguous 4 KiB pages (`256 KiB` total) containing 1024 distinct
  // TBs with same-page direct jumps (`jal x0, +8` between 16-byte blocks) so
  // 4 concurrent harts repeatedly overflow the 64 KiB shared `CodeCache` and
  // exercise atomic same-page chaining + global safepoint flushes.
  constexpr size_t kWordsPerPage = 1024U;
  std::vector<uint32_t> stress_pages(kNumPages * kWordsPerPage, EncodeNop());
  for (uint32_t p = 0; p < kNumPages; ++p) {
    const size_t page_base = static_cast<size_t>(p) * kWordsPerPage;
    for (uint32_t b = 0; b < kBlocksPerPage; ++b) {
      const size_t blk = page_base + static_cast<size_t>(b) * 4U;
      stress_pages[blk + 0U] = EncodeAddi(1, 10, 10);    // addi a0, a0, 1
      if (b + 1U < kBlocksPerPage) {
        stress_pages[blk + 1U] = EncodeAddi(1, 31, 31);  // addi t6, t6, 1
        stress_pages[blk + 2U] = EncodeJal(8, 0);        // jal x0, +8 (next block on same page)
      } else {
        stress_pages[blk + 1U] = EncodeJalr(0, 1, 0);    // jalr x0, ra, 0 (ret)
      }
    }
  }

  // Dedicated SMC page: initially returns `1`, patched live by Hart 0 to return `7`.
  const uint32_t kPatchedAddiInsn = EncodeAddi(7, 0, 10);  // addi a0, x0, 7
  std::vector<uint32_t> smc_page = {
      EncodeAddi(1, 0, 10),                                // addi a0, x0, 1
      EncodeJalr(0, 1, 0),                                 // ret
  };

  // Main multi-hart stress driver at `kCodeBase`.
  // Data layout at `kDataBase`:
  //   +0x00: smc_ready (0 -> 1 after Hart 0 patches `kSmcPage`)
  //   +0x08: workers_done (0..4)
  //   +0x10..+0x28: hart_sum[0..3]
  //   +0x30..+0x48: hart_smc_val[0..3]
  //   +0x50: pre_smc_barrier (0..3)
  std::vector<uint32_t> code;
  EmitLoadAddr32(code, 8, static_cast<uint32_t>(kDataBase));            // s0 = kDataBase
  code.push_back(EncodeCsrrs(9, prism::csr::kMhartid, 0));              // s1 = mhartid
  EmitLoadAddr32(code, 18, static_cast<uint32_t>(kStressPagesBase));    // s2 = kStressPagesBase
  EmitLoadAddr32(code, 19, static_cast<uint32_t>(kSmcPage));            // s3 = kSmcPage
  code.push_back(EncodeAddi(0, 0, 22));                                 // s6 = 0 (sum)
  code.push_back(EncodeAddi(static_cast<int32_t>(kNumPages), 0, 23));   // s7 = 64
  code.push_back(EncodeAddi(static_cast<int32_t>(kNumRounds), 0, 24));  // s8 = 3

  // If `mhartid == 3`, branch to `hart3_wfi` (sleeps in WFI across safepoints).
  code.push_back(EncodeAddi(3, 0, 5));  // t0 = 3
  const size_t beq_hart3_idx = code.size();
  code.push_back(0);                    // Patched: `beq s1, t0, hart3_wfi`

  // Harts 0, 1, 2: first invoke `kSmcPage` before patching so all 3 harts cache
  // the original TB in `SharedTbStore` and their `LocalVaddrCache`.
  code.push_back(EncodeJalr(0, 19, 1));   // jalr ra, s3, 0
  code.push_back(EncodeAdd(22, 22, 10));  // s6 += a0 (+1)
  code.push_back(EncodeAddi(0, 0, 20));   // s4 = 0 (round)

  const size_t round_loop_idx = code.size();
  code.push_back(EncodeAddi(0, 0, 21));  // s5 = 0 (page)

  const size_t page_loop_idx = code.size();
  code.push_back(EncodeSlli(12U, 21, 5));  // t0 = s5 << 12
  code.push_back(EncodeAdd(5, 18, 5));     // t0 = s2 + (s5 << 12)
  code.push_back(EncodeAddi(0, 0, 10));    // a0 = 0
  code.push_back(EncodeJalr(0, 5, 1));     // jalr ra, t0, 0
  code.push_back(EncodeAdd(22, 22, 10));   // s6 += a0 (+16)
  code.push_back(EncodeAddi(1, 21, 21));   // s5 += 1
  code.push_back(EncodeBne(static_cast<int32_t>((page_loop_idx - code.size()) * 4), 23, 21));

  // After round 0, warm `kSmcPage` into `SharedTbStore` + each hart's
  // `LocalVaddrCache` (in case round 0's 64 KiB flushes evicted it), synchronize
  // Harts 0..2, and perform live cross-hart SMC on `kSmcPage`.
  const size_t bne_skip_smc_idx = code.size();
  code.push_back(0);                                          // Patched: `bne s4, x0, after_smc`

  code.push_back(EncodeJalr(0, 19, 1));                       // Warm `kSmcPage` right before SMC
  code.push_back(EncodeAddi(1, 0, 6));                        // t1 = 1
  code.push_back(EncodeAddi(0x50, 8, 7));                     // t2 = &pre_smc_barrier
  code.push_back(EncodeAmo(0x00U, true, true, 6, 7, 3U, 0));  // pre_smc_barrier++
  code.push_back(EncodeAddi(3, 0, 28));                       // t3 = 3
  const size_t wait_pre_smc_idx = code.size();
  code.push_back(EncodeLd(0x50, 8, 29));                      // t4 = pre_smc_barrier
  code.push_back(EncodeBne(static_cast<int32_t>((wait_pre_smc_idx - code.size()) * 4), 28, 29));

  const size_t bne_not_hart0_smc_idx = code.size();
  code.push_back(0);  // Patched: `bne s1, x0, wait_smc_ready`

  // Hart 0 patches `kSmcPage[0]` to `addi a0, x0, 7` and publishes `smc_ready = 1`.
  EmitLoadAddr32(code, 28, kPatchedAddiInsn);
  code.push_back(EncodeSw(0, 28, 19));  // *(uint32_t*)kSmcPage = addi a0, x0, 7
  code.push_back(EncodeFenceRwRw());
  code.push_back(EncodeSd(0, 6, 8));    // smc_ready = 1
  const size_t jal_call_smc_idx = code.size();
  code.push_back(0);                    // Patched: `jal x0, call_smc`

  // Harts 1 & 2 wait for `smc_ready != 0`.
  const size_t wait_smc_ready_idx = code.size();
  code.push_back(EncodeLd(0, 8, 29));
  code.push_back(EncodeBeq(static_cast<int32_t>((wait_smc_ready_idx - code.size()) * 4), 0, 29));
  code.push_back(EncodeFenceRwRw());

  // All 3 harts invoke patched `kSmcPage` and record `hart_smc_val[mhartid]`.
  const size_t call_smc_idx = code.size();
  code.push_back(EncodeJalr(0, 19, 1));   // jalr ra, s3, 0
  code.push_back(EncodeSlli(3U, 9, 5));   // t0 = mhartid * 8
  code.push_back(EncodeAdd(5, 8, 5));     // t0 = kDataBase + mhartid * 8
  code.push_back(EncodeSd(0x30, 10, 5));  // hart_smc_val[mhartid] = a0

  const size_t after_smc_idx = code.size();
  code.push_back(EncodeAddi(1, 20, 20));  // s4 += 1
  code.push_back(EncodeBne(static_cast<int32_t>((round_loop_idx - code.size()) * 4), 24, 20));

  // Store `hart_sum[mhartid]` and increment `workers_done`.
  code.push_back(EncodeSlli(3U, 9, 5));
  code.push_back(EncodeAdd(5, 8, 5));
  code.push_back(EncodeSd(0x10, 22, 5));  // hart_sum[mhartid] = s6
  code.push_back(EncodeAddi(1, 0, 6));
  code.push_back(EncodeAddi(8, 8, 7));    // t2 = &workers_done
  code.push_back(EncodeAmo(0x00U, true, true, 6, 7, 3U, 0));

  const size_t bne_worker_park_idx = code.size();
  code.push_back(0);  // Patched: `bne s1, x0, park_wfi`

  // Hart 0 waits for Harts 0..2 (`workers_done == 3`), wakes Hart 3 via CLINT
  // MSIP[3], waits for `workers_done == 4`, and triggers `SifiveTest` poweroff.
  code.push_back(EncodeAddi(3, 0, 28));
  const size_t wait_3_done_idx = code.size();
  code.push_back(EncodeLd(8, 8, 29));
  code.push_back(EncodeBne(static_cast<int32_t>((wait_3_done_idx - code.size()) * 4), 28, 29));

  EmitLoadAddr32(code, 28, static_cast<uint32_t>(prism::Clint::kBaseAddr + 12ULL));
  code.push_back(EncodeSw(0, 6, 28));  // MSIP[3] = 1

  code.push_back(EncodeAddi(4, 0, 28));
  const size_t wait_4_done_idx = code.size();
  code.push_back(EncodeLd(8, 8, 29));
  code.push_back(EncodeBne(static_cast<int32_t>((wait_4_done_idx - code.size()) * 4), 28, 29));

  EmitSifivePoweroffPass(code, 30, 31);

  // Hart 3: enable `mie.MSIE`, sleep in `WFI` while Harts 0..2 run repeated
  // safepoint flushes, then wake on MSIP[3], verify patched `kSmcPage`, run
  // one pass over all 64 pages, record results, and signal `workers_done`.
  const size_t hart3_wfi_idx = code.size();
  code.push_back(EncodeAddi(8, 0, 5));                  // t0 = mie.MSIE (bit 3)
  code.push_back(EncodeCsrrs(0, prism::csr::kMie, 5));  // mie |= MSIE
  EmitLoadAddr32(code, 28, static_cast<uint32_t>(prism::Clint::kBaseAddr + 12ULL));
  const size_t hart3_sleep_idx = code.size();
  code.push_back(EncodeWfi());
  code.push_back(EncodeI(0, 28, 2U, 29, 0x03U));  // lw t4, 0(t3) (MSIP[3])
  code.push_back(EncodeBeq(static_cast<int32_t>((hart3_sleep_idx - code.size()) * 4), 0, 29));
  code.push_back(EncodeSw(0, 0, 28));             // MSIP[3] = 0
  code.push_back(EncodeFenceRwRw());

  // Call patched `kSmcPage` -> `hart_smc_val[3]`.
  code.push_back(EncodeJalr(0, 19, 1));
  code.push_back(EncodeSd(0x48, 10, 8));

  // Execute 1 pass across all 64 pages -> `hart_sum[3]`.
  code.push_back(EncodeAddi(0, 0, 21));
  const size_t hart3_page_loop_idx = code.size();
  code.push_back(EncodeSlli(12U, 21, 5));
  code.push_back(EncodeAdd(5, 18, 5));
  code.push_back(EncodeAddi(0, 0, 10));
  code.push_back(EncodeJalr(0, 5, 1));
  code.push_back(EncodeAdd(22, 22, 10));
  code.push_back(EncodeAddi(1, 21, 21));
  code.push_back(EncodeBne(static_cast<int32_t>((hart3_page_loop_idx - code.size()) * 4), 23, 21));

  code.push_back(EncodeSd(0x28, 22, 8));  // hart_sum[3] = s6
  code.push_back(EncodeAddi(1, 0, 6));
  code.push_back(EncodeAddi(8, 8, 7));
  code.push_back(EncodeAmo(0x00U, true, true, 6, 7, 3U, 0));  // workers_done++

  // Park non-primary harts in `WFI` until Hart 0 shuts down the machine.
  const size_t park_wfi_idx = code.size();
  code.push_back(EncodeWfi());
  code.push_back(EncodeJal(-4, 0));

  // Patch forward branches.
  code[beq_hart3_idx] = EncodeBeq(static_cast<int32_t>((hart3_wfi_idx - beq_hart3_idx) * 4), 5, 9);
  code[bne_skip_smc_idx] =
      EncodeBne(static_cast<int32_t>((after_smc_idx - bne_skip_smc_idx) * 4), 0, 20);
  code[bne_not_hart0_smc_idx] =
      EncodeBne(static_cast<int32_t>((wait_smc_ready_idx - bne_not_hart0_smc_idx) * 4), 0, 9);
  code[jal_call_smc_idx] =
      EncodeJal(static_cast<int32_t>((call_smc_idx - jal_call_smc_idx) * 4), 0);
  code[bne_worker_park_idx] =
      EncodeBne(static_cast<int32_t>((park_wfi_idx - bne_worker_park_idx) * 4), 0, 9);

  TempElfFile elf("shared_tiny_cache_stress", kCodeBase,
                  {{kCodeBase, code}, {kSmcPage, smc_page}, {kStressPagesBase, stress_pages}});

  MachineConfig cfg{};
  cfg.kernel_path = elf.Path();
  cfg.ram_mb = 8;
  cfg.num_harts = 4;
  cfg.exec_mode = MachineConfig::ExecMode::JIT;
  cfg.enable_stdin = false;
  cfg.shared_code_cache_bytes = kTinySharedCacheBytes;

  auto machine_res = Machine::Create(cfg);
  ASSERT_TRUE(machine_res.IsOk()) << machine_res.GetStatus().Message();
  auto machine = std::move(machine_res).Value();

  auto rc = machine->Run();
  ASSERT_TRUE(rc.IsOk()) << rc.GetStatus().Message();
  EXPECT_EQ(rc.Value(), 0);

  // Verify repeated safepoint flushes and live cross-hart SMC invalidation ran.
  EXPECT_GE(machine->Stats().code_cache_flushes, 2ULL);
  EXPECT_GE(machine->Stats().page_invalidations, 1ULL);

  // Verify exact deterministic results for all 4 harts.
  const uint64_t expected_worker_sum = 1ULL + uint64_t{kNumRounds} * kNumPages * kBlocksPerPage;
  const uint64_t expected_hart3_sum = uint64_t{kNumPages} * kBlocksPerPage;
  for (uint32_t h = 0; h < 4U; ++h) {
    uint64_t sum = 0;
    uint64_t smc_val = 0;
    ASSERT_TRUE(machine->Bus().ReadPhys(kDataBase + 0x10ULL + h * 8ULL, 8, sum));
    ASSERT_TRUE(machine->Bus().ReadPhys(kDataBase + 0x30ULL + h * 8ULL, 8, smc_val));
    EXPECT_EQ(sum, (h < 3U) ? expected_worker_sum : expected_hart3_sum) << "hart " << h;
    EXPECT_EQ(smc_val, 7ULL) << "hart " << h;
  }
}

TEST(SmpTest, SdtrigPerHartIsolationAcrossSharedCodeAndDataPages) {
  if (!prism::HostHasJitBackend()) {
    GTEST_SKIP() << "Host JIT backend not yet implemented for this architecture";
  }

  // Verify that under `--smp 2` with `SharedTbStore`, Hart 1 arming per-hart
  // `Sdtrig` execute + store triggers on shared code/data pages traps ONLY on
  // Hart 1 while Hart 0 executes the exact same shared pages 64 times with zero traps.
  constexpr uint64_t kSharedFnPage = 0x8000'3000ULL;
  constexpr uint64_t kSharedDataPage = 0x8000'4000ULL;
  constexpr uint64_t kTrapPage = 0x8000'5000ULL;

  auto encode_or = [](uint8_t rs2, uint8_t rs1, uint8_t rd) -> uint32_t {
    return (uint32_t{rs2 & 0x1FU} << 20) | (uint32_t{rs1 & 0x1FU} << 15) | (6U << 12) |
           (uint32_t{rd & 0x1FU} << 7) | 0x33U;
  };
  auto encode_slli = [](uint32_t shamt, uint8_t rs1, uint8_t rd) -> uint32_t {
    return ((shamt & 0x3FU) << 20) | (uint32_t{rs1 & 0x1FU} << 15) | (1U << 12) |
           (uint32_t{rd & 0x1FU} << 7) | 0x13U;
  };
  auto encode_csrrsi = [](uint8_t rd, uint16_t csr, uint8_t zimm) -> uint32_t {
    return (uint32_t{csr} << 20) | (uint32_t{zimm & 0x1FU} << 15) | (6U << 12) |
           (uint32_t{rd & 0x1FU} << 7) | 0x73U;
  };
  auto encode_jalr = [](int32_t imm12, uint8_t rs1, uint8_t rd) -> uint32_t {
    return ((static_cast<uint32_t>(imm12) & 0xFFFU) << 20) | (uint32_t{rs1 & 0x1FU} << 15) |
           (uint32_t{rd & 0x1FU} << 7) | 0x67U;
  };
  auto emit_mcontrol6 = [&](std::vector<uint32_t>& out, uint8_t dst, uint8_t tmp, uint32_t lo) {
    out.push_back(EncodeAddi(6, 0, dst));
    out.push_back(encode_slli(60, dst, dst));
    out.push_back(EncodeAddi(static_cast<int32_t>(lo), 0, tmp));
    out.push_back(encode_or(tmp, dst, dst));
  };

  // Shared helper at `kSharedFnPage`:
  //   +0: addi s2, s2, 1     (execute trigger armed here ONLY on Hart 1)
  //   +4: sd   s2, 0(s3)     (store trigger armed at `kSharedDataPage` ONLY on Hart 1)
  //   +8: ret
  const std::vector<uint32_t> shared_fn = {
      EncodeAddi(1, 18, 18),
      EncodeSd(0, 18, 19),
      encode_jalr(0, 1, 0),
  };

  // Per-hart trap handler at `kTrapPage`: increment `s4` (x20), advance `mepc += 4`, `mret`.
  const std::vector<uint32_t> trap_fn = {
      EncodeAddi(1, 20, 20), EncodeCsrrs(5, prism::csr::kMepc, 0),
      EncodeAddi(4, 5, 5),   EncodeCsrrw(0, prism::csr::kMepc, 5),
      0x3020'0073U,  // mret
  };

  std::vector<uint32_t> main_code;
  EmitLoadAddr32(main_code, 8, static_cast<uint32_t>(kDataBase));
  EmitLoadAddr32(main_code, 17, static_cast<uint32_t>(kSharedFnPage));
  EmitLoadAddr32(main_code, 19, static_cast<uint32_t>(kSharedDataPage));
  EmitLoadAddr32(main_code, 5, static_cast<uint32_t>(kTrapPage));
  main_code.push_back(EncodeCsrrw(0, prism::csr::kMtvec, 5));
  main_code.push_back(encode_csrrsi(0, prism::csr::kMstatus, 8U));  // MIE = 1 on both harts
  main_code.push_back(EncodeCsrrs(9, prism::csr::kMhartid, 0));

  const size_t bne_hart1_idx = main_code.size();
  main_code.push_back(0);  // Patched below: `bne s1, x0, hart1_entry`

  // Hart 0: run `shared_fn` 64 times with no triggers armed, wait for Hart 1 done, poweroff.
  main_code.push_back(EncodeAddi(64, 0, 21));
  const size_t h0_loop_idx = main_code.size();
  main_code.push_back(encode_jalr(0, 17, 1));
  main_code.push_back(EncodeAddi(-1, 21, 21));
  main_code.push_back(EncodeBne(static_cast<int32_t>((h0_loop_idx - main_code.size()) * 4), 0, 21));

  // Wait for Hart 1 (`kDataBase + 0` == 1).
  const size_t wait_h1_idx = main_code.size();
  main_code.push_back(EncodeLd(0, 8, 22));
  main_code.push_back(EncodeBeq(static_cast<int32_t>((wait_h1_idx - main_code.size()) * 4), 0, 22));
  main_code.push_back(EncodeSd(8, 20, 8));   // hart0 trap count -> kDataBase + 8
  main_code.push_back(EncodeSd(16, 18, 8));  // hart0 exec count -> kDataBase + 16
  EmitSifivePoweroffPass(main_code, 30, 31);

  // Hart 1: arm Trigger 0 (`execute=1` at `kSharedFnPage`) and Trigger 1 (`store=1` at
  // `kSharedDataPage`), call `shared_fn` once -> must take 2 Breakpoint traps!
  const size_t hart1_entry_idx = main_code.size();
  main_code.push_back(EncodeCsrrw(0, prism::csr::kTselect, 0));
  main_code.push_back(EncodeCsrrw(0, prism::csr::kTdata2, 17));
  emit_mcontrol6(main_code, 5, 6,
                 static_cast<uint32_t>(prism::csr::kMcontrol6M | prism::csr::kMcontrol6Execute));
  main_code.push_back(EncodeCsrrw(0, prism::csr::kTdata1, 5));

  main_code.push_back(EncodeAddi(1, 0, 5));
  main_code.push_back(EncodeCsrrw(0, prism::csr::kTselect, 5));
  main_code.push_back(EncodeCsrrw(0, prism::csr::kTdata2, 19));
  emit_mcontrol6(main_code, 5, 6,
                 static_cast<uint32_t>(prism::csr::kMcontrol6M | prism::csr::kMcontrol6Store));
  main_code.push_back(EncodeCsrrw(0, prism::csr::kTdata1, 5));

  main_code.push_back(encode_jalr(0, 17, 1));
  main_code.push_back(EncodeSd(24, 20, 8));  // hart1 trap count -> kDataBase + 24
  main_code.push_back(EncodeSd(32, 18, 8));  // hart1 exec count -> kDataBase + 32 (must be 0!)
  main_code.push_back(EncodeAddi(1, 0, 5));
  main_code.push_back(EncodeAmo(0x00U, true, true, 5, 8, 3U, 0));  // hart1_done = 1
  main_code.push_back(EncodeWfi());
  main_code.push_back(EncodeJal(-4, 0));

  main_code[bne_hart1_idx] =
      EncodeBne(static_cast<int32_t>((hart1_entry_idx - bne_hart1_idx) * 4), 0, 9);

  TempElfFile elf("smp_sdtrig_isolation", kCodeBase,
                  {{kCodeBase, main_code}, {kSharedFnPage, shared_fn}, {kTrapPage, trap_fn}});

  MachineConfig cfg{};
  cfg.kernel_path = elf.Path();
  cfg.ram_mb = 4;
  cfg.num_harts = 2;
  cfg.exec_mode = MachineConfig::ExecMode::JIT;
  cfg.enable_stdin = false;

  auto machine_res = Machine::Create(cfg);
  ASSERT_TRUE(machine_res.IsOk()) << machine_res.GetStatus().Message();
  auto machine = std::move(machine_res).Value();
  const auto rc = machine->Run();
  ASSERT_TRUE(rc.IsOk()) << rc.GetStatus().Message();
  EXPECT_EQ(rc.Value(), 0);

  uint64_t h0_traps = 99;
  uint64_t h0_execs = 0;
  uint64_t h1_traps = 0;
  uint64_t h1_execs = 99;
  ASSERT_TRUE(machine->Bus().ReadPhys(kDataBase + 8ULL, 8, h0_traps));
  ASSERT_TRUE(machine->Bus().ReadPhys(kDataBase + 16ULL, 8, h0_execs));
  ASSERT_TRUE(machine->Bus().ReadPhys(kDataBase + 24ULL, 8, h1_traps));
  ASSERT_TRUE(machine->Bus().ReadPhys(kDataBase + 32ULL, 8, h1_execs));
  EXPECT_EQ(h0_traps, 0ULL);
  EXPECT_EQ(h0_execs, 64ULL);
  EXPECT_EQ(h1_traps, 2ULL);
  EXPECT_EQ(h1_execs, 0ULL);
}

}  // namespace
