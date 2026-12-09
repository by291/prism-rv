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

#include "common/rv64_asm.hpp"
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

using namespace prism::test_asm;

using prism::Addr;
using prism::ErrorCode;
using prism::Machine;
using prism::MachineConfig;
using prism::RegIdx;

constexpr Addr kCodeBase = 0x8000'0000ULL;
constexpr Addr kHotCodePage = 0x8000'1000ULL;
constexpr Addr kDataBase = 0x8000'2000ULL;

// Emits a `lui + addi` sequence to materialize a 32-bit zero-extended address
// (`addr < 0x8000'0000` or sign-extended high bit handled via `srli`/`slli`).
// For `0x8000'xxxx` (bit 31 set, which `lui` sign-extends to `0xFFFF'FFFF'8000'xxxx`),
// clear upper 32 bits with `slli rd, rd, 32; srli rd, rd, 32`.
void EmitLoadAddr32(std::vector<uint32_t>& code, RegIdx rd, uint32_t addr) {
  const int32_t lo12 = static_cast<int32_t>(addr << 20) >> 20;
  const uint32_t hi20 = (addr - static_cast<uint32_t>(lo12)) >> 12;
  code.push_back(Lui(rd, hi20));
  if (lo12 != 0) {
    code.push_back(Addi(rd, rd, lo12));
  }
  if ((addr & 0x8000'0000U) != 0U) {
    code.push_back(Slli(rd, rd, 32U));
    code.push_back(Srli(rd, rd, 32U));
  }
}

void EmitSifivePoweroffPass(std::vector<uint32_t>& code, RegIdx tmp_addr, RegIdx tmp_val) {
  // `SifiveTest::kBaseAddr = 0x0010'0000`, `kFinisherPass = 0x5555`.
  code.push_back(Lui(tmp_addr, static_cast<uint32_t>(prism::SifiveTest::kBaseAddr >> 12)));
  code.push_back(Lui(tmp_val, 0x5U));
  code.push_back(Addi(tmp_val, tmp_val, 0x555));
  code.push_back(Sw(tmp_val, tmp_addr, 0));
  code.push_back(Jal(0, 0));  // Fallback spin until shutdown completes.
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
    cfg.boot.kernel_path = elf.Path();
    cfg.platform.ram_mb = 4;
    cfg.platform.num_harts = 0;
    cfg.runtime.enable_stdin = false;
    auto res = Machine::Create(cfg);
    ASSERT_FALSE(res.IsOk());
    EXPECT_EQ(res.GetStatus().Code(), ErrorCode::INVALID_ARGUMENT);
  }

  // `--smp 9` (exceeds `Clint::kMaxHarts == 8`) must fail with `INVALID_ARGUMENT`.
  {
    MachineConfig cfg{};
    cfg.boot.kernel_path = elf.Path();
    cfg.platform.ram_mb = 4;
    cfg.platform.num_harts = 9;
    cfg.runtime.enable_stdin = false;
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
  code.push_back(Addi(9, 0, kItersPerHart));  // s1 = 2000
  code.push_back(Addi(5, 0, 1));              // t0 = 1

  const size_t loop_top_idx = code.size();

  // 1. `amoadd.d.aqrl x0, t0, (s0)` -> `amoadd_counter += 1`
  code.push_back(AmoaddD(0, 8, 5, /*aq=*/true, /*rl=*/true));

  // 2. `amoswap.w.aq` spinlock at `s0 + 8` protecting non-atomic `locked_counter` at `s0 + 16`.
  code.push_back(Addi(6, 8, 8));                                 // t1 = s0 + 8
  const size_t lock_loop_idx = code.size();
  code.push_back(AmoswapW(7, 6, 5, /*aq=*/true, /*rl=*/false));  // amoswap.w.aq t2, t0, (t1)
  code.push_back(Bne(7, 0, static_cast<int32_t>((lock_loop_idx - code.size()) * 4)));
  code.push_back(Ld(28, 8, 16));                                 // ld t3, 16(s0)
  code.push_back(Addi(28, 28, 1));                               // addi t3, t3, 1
  code.push_back(Sd(28, 8, 16));                                 // sd t3, 16(s0)
  code.push_back(AmoswapW(0, 6, 0, /*aq=*/false, /*rl=*/true));  // amoswap.w.rl x0, x0, (t1)

  // 3. `lr.d.aq` / `sc.d.rl` CAS increment on `lrsc_counter` at `s0 + 24`.
  code.push_back(Addi(6, 8, 24));                            // t1 = s0 + 24
  const size_t lrsc_loop_idx = code.size();
  code.push_back(LrD(7, 6, /*aq=*/true, /*rl=*/false));      // lr.d.aq t2, (t1)
  code.push_back(Addi(7, 7, 1));                             // addi t2, t2, 1
  code.push_back(ScD(28, 6, 7, /*aq=*/false, /*rl=*/true));  // sc.d.rl t3, t2, (t1)
  code.push_back(Bne(28, 0, static_cast<int32_t>((lrsc_loop_idx - code.size()) * 4)));

  // Loop decrement & branch back to `loop_top`.
  code.push_back(Addi(9, 9, -1));
  code.push_back(Bne(9, 0, static_cast<int32_t>((loop_top_idx - code.size()) * 4)));

  // Signal completion: `done_harts` at `s0 + 32`.
  code.push_back(Addi(6, 8, 32));
  code.push_back(AmoaddD(0, 6, 5, /*aq=*/true, /*rl=*/true));

  // Workers park cleanly; Hart 0 waits for all 4 harts and powers off via SiFive Test.
  code.push_back(Csrrs(7, prism::csr::kMhartid, 0));
  const size_t bne_worker_idx = code.size();
  code.push_back(0);  // Patched below: `bne t2, x0, worker_halt`

  const size_t wait_all_idx = code.size();
  code.push_back(Ld(28, 8, 32));
  code.push_back(Addi(29, 0, static_cast<int32_t>(kNumHarts)));
  code.push_back(Bne(28, 29, static_cast<int32_t>((wait_all_idx - code.size()) * 4)));
  code.push_back(FenceRwRw());
  EmitSifivePoweroffPass(code, 30, 31);

  const size_t worker_halt_idx = code.size();
  code.push_back(Wfi());
  code.push_back(Jal(0, -4));

  code[bne_worker_idx] = Bne(7, 0, static_cast<int32_t>((worker_halt_idx - bne_worker_idx) * 4));

  const std::string tag =
      (GetParam() == MachineConfig::ExecMode::JIT) ? "atomic_jit" : "atomic_interp";
  TempElfFile elf(tag, kCodeBase, {{kCodeBase, code}});

  MachineConfig cfg{};
  cfg.boot.kernel_path = elf.Path();
  cfg.platform.ram_mb = 4;
  cfg.platform.num_harts = kNumHarts;
  cfg.platform.exec_mode = GetParam();
  cfg.runtime.enable_stdin = false;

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
  code.push_back(Csrrs(9, prism::csr::kMhartid, 0));
  code.push_back(Addi(5, 0, 1));
  code.push_back(Addi(6, 0, 8));

  const size_t beq_hart0_idx = code.size();
  code.push_back(0);  // Patched below: `beq s1, x0, hart0_main`

  // Worker path (Harts 1 & 2): install `mtvec` = `trap_handler`, enable MSIE & MIE,
  // publish readiness, and sleep in `wfi` until Hart 0 sends CLINT `msip`.
  const size_t patch_mtvec_idx = code.size();
  // Reserve 4 instructions for `EmitLoadAddr32(code, 7, trap_handler_pc)` (bit 31 set).
  code.resize(code.size() + 4U, Nop());
  code.push_back(Csrrw(0, prism::csr::kMtvec, 7));
  code.push_back(Csrrs(0, prism::csr::kMie, 6));
  code.push_back(Csrrs(0, prism::csr::kMstatus, 6));
  code.push_back(AmoaddD(0, 8, 5, /*aq=*/true, /*rl=*/true));  // ready_harts += 1

  const size_t worker_wfi_idx = code.size();
  code.push_back(Wfi());
  code.push_back(Jal(0, static_cast<int32_t>((worker_wfi_idx - code.size()) * 4)));

  // Trap handler (4-byte aligned): clear own `msip[mhartid]`, increment `woken_harts`,
  // mask `mie.MSIE`, and `mret`.
  const size_t trap_handler_idx = code.size();
  const uint32_t trap_handler_pc =
      static_cast<uint32_t>(kCodeBase + trap_handler_idx * sizeof(uint32_t));
  code.push_back(Lui(28, static_cast<uint32_t>(prism::Clint::kBaseAddr >> 12)));
  code.push_back(Slli(29, 9, 2U));                // t4 = mhartid * 4
  code.push_back(Add(28, 28, 29));                // t3 = CLINT + 4 * mhartid
  code.push_back(Sw(0, 28, 0));                   // msip[mhartid] = 0
  code.push_back(Addi(30, 8, 8));                 // t5 = &woken_harts
  code.push_back(AmoaddD(0, 30, 5, /*aq=*/true, /*rl=*/true));
  code.push_back(Csrrc(0, prism::csr::kMie, 6));  // disable MSIE after handling
  code.push_back(Mret());

  // Hart 0 path: wait for 2 workers ready, send `msip[1]=1` and `msip[2]=1`,
  // wait for `woken_harts == 2`, then poweroff cleanly.
  const size_t hart0_main_idx = code.size();
  const size_t wait_ready_idx = code.size();
  code.push_back(Ld(28, 8, 0));
  code.push_back(Addi(29, 0, 2));
  code.push_back(Bne(28, 29, static_cast<int32_t>((wait_ready_idx - code.size()) * 4)));

  code.push_back(Lui(28, static_cast<uint32_t>(prism::Clint::kBaseAddr >> 12)));
  code.push_back(Sw(5, 28, 4));  // msip[1] = 1
  code.push_back(Sw(5, 28, 8));  // msip[2] = 1

  const size_t wait_woken_idx = code.size();
  code.push_back(Ld(28, 8, 8));
  code.push_back(Addi(29, 0, 2));
  code.push_back(Bne(28, 29, static_cast<int32_t>((wait_woken_idx - code.size()) * 4)));
  EmitSifivePoweroffPass(code, 30, 31);

  // Patch forward branch and trap handler address.
  code[beq_hart0_idx] = Beq(9, 0, static_cast<int32_t>((hart0_main_idx - beq_hart0_idx) * 4));
  std::vector<uint32_t> load_mtvec;
  EmitLoadAddr32(load_mtvec, 7, trap_handler_pc);
  ASSERT_LE(load_mtvec.size(), 4U);
  for (size_t i = 0; i < load_mtvec.size(); ++i) {
    code[patch_mtvec_idx + i] = load_mtvec[i];
  }

  const std::string tag = (GetParam() == MachineConfig::ExecMode::JIT) ? "ipi_jit" : "ipi_interp";
  TempElfFile elf(tag, kCodeBase, {{kCodeBase, code}});

  MachineConfig cfg{};
  cfg.boot.kernel_path = elf.Path();
  cfg.platform.ram_mb = 4;
  cfg.platform.num_harts = kNumHarts;
  cfg.platform.exec_mode = GetParam();
  cfg.runtime.enable_stdin = false;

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
  main_code.push_back(Addi(5, 0, 1));  // t0 = 1
  main_code.push_back(Csrrs(6, prism::csr::kMhartid, 0));

  const size_t bne_hart1_idx = main_code.size();
  main_code.push_back(0);  // Patched below: `bne t1, x0, hart1_entry`

  // Hart 0: warm SoftTLB `write_tag` on `kHotCodePage` (`+0x7F8` fits in 12-bit signed imm).
  main_code.push_back(Sw(0, 9, 0x7F8));
  main_code.push_back(Addi(7, 8, 16));  // &hart0_warmed
  main_code.push_back(AmoaddD(0, 7, 5, /*aq=*/true, /*rl=*/true));

  // Wait for Hart 1 to enter the hot compiled page.
  const size_t wait_in_loop_idx = main_code.size();
  main_code.push_back(Ld(28, 8, 0));
  main_code.push_back(Beq(28, 0, static_cast<int32_t>((wait_in_loop_idx - main_code.size()) * 4)));

  // Overwrite Hart 1's `jal x0, 0` at `kHotCodePage + 8` with `nop` (`0x0000'0013`).
  main_code.push_back(Addi(29, 0, 0x13));
  main_code.push_back(Sw(29, 9, 8));
  main_code.push_back(FenceRwRw());

  // Wait for Hart 1 to break out of the patched loop and set `hart1_exited == 1`.
  const size_t wait_exited_idx = main_code.size();
  main_code.push_back(Ld(28, 8, 8));
  main_code.push_back(Beq(28, 0, static_cast<int32_t>((wait_exited_idx - main_code.size()) * 4)));
  EmitSifivePoweroffPass(main_code, 30, 31);

  // Hart 1: wait for Hart 0 to warm its SoftTLB, then jump to `kHotCodePage`.
  const size_t hart1_entry_idx = main_code.size();
  main_code.push_back(Ld(28, 8, 16));
  main_code.push_back(Beq(28, 0, static_cast<int32_t>((hart1_entry_idx - main_code.size()) * 4)));
  main_code.push_back(Jalr(0, 9, 0));

  main_code[bne_hart1_idx] = Bne(6, 0, static_cast<int32_t>((hart1_entry_idx - bne_hart1_idx) * 4));

  // Hot code page at `kHotCodePage`:
  //   +0x00: amoadd.d.aqrl x0, t0, (s0)   // hart1_in_loop = 1
  //   +0x04: fence rw, rw
  //   +0x08: jal x0, 0                    // patched to `nop` by Hart 0!
  //   +0x0C: addi t2, s0, 8               // &hart1_exited
  //   +0x10: amoadd.d.aqrl x0, t0, (t2)   // hart1_exited = 1
  //   +0x14: wfi
  //   +0x18: jal x0, -4
  std::vector<uint32_t> hot_page_code;
  hot_page_code.push_back(AmoaddD(0, 8, 5, /*aq=*/true, /*rl=*/true));
  hot_page_code.push_back(FenceRwRw());
  hot_page_code.push_back(Jal(0, 0));
  hot_page_code.push_back(Addi(7, 8, 8));
  hot_page_code.push_back(AmoaddD(0, 7, 5, /*aq=*/true, /*rl=*/true));
  hot_page_code.push_back(Wfi());
  hot_page_code.push_back(Jal(0, -4));

  TempElfFile elf("live_smc", kCodeBase, {{kCodeBase, main_code}, {kHotCodePage, hot_page_code}});

  MachineConfig cfg{};
  cfg.boot.kernel_path = elf.Path();
  cfg.platform.ram_mb = 4;
  cfg.platform.num_harts = 2;
  cfg.platform.exec_mode = MachineConfig::ExecMode::JIT;
  cfg.runtime.enable_stdin = false;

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
  code.push_back(Csrrs(9, prism::csr::kMhartid, 0));          // s1 = mhartid
  const size_t bne_hart1_idx = code.size();
  code.push_back(0);  // Patched below: `bne s1, x0, hart1_spin`

  // Hart 0: configure UART0 RX IRQ enable (`IER = 1`), PLIC priority/enable/threshold
  // for Hart 0 M-mode context 0, install `mtvec`, enable `mie.MEIE` + `mstatus.MIE`,
  // then park in `wfi`.
  code.push_back(Lui(5, static_cast<uint32_t>(prism::Uart16550::kBaseAddr >> 12)));  // t0
  code.push_back(Addi(6, 0, 1));                                                     // t1 = 1
  code.push_back(Sb(6, 5, 1));  // UART IER = 0x01 (RX ready IRQ)

  code.push_back(Lui(7, static_cast<uint32_t>(prism::Plic::kBaseAddr >> 12)));  // t2 = PLIC
  code.push_back(Sw(6, 7, 40));          // PLIC priority[10] = 1
  EmitLoadAddr32(code, 28, static_cast<uint32_t>(prism::Plic::kBaseAddr + 0x2000ULL));
  code.push_back(Addi(29, 0, 1 << 10));  // bit 10 = UART IRQ 10
  code.push_back(Sw(29, 28, 0));         // PLIC enable[ctx 0] = (1 << 10)
  EmitLoadAddr32(code, 28, static_cast<uint32_t>(prism::Plic::kBaseAddr + 0x200000ULL));
  code.push_back(Sw(0, 28, 0));          // PLIC threshold[ctx 0] = 0

  const size_t patch_mtvec_idx = code.size();
  code.resize(code.size() + 4U, Nop());
  code.push_back(Csrrw(0, prism::csr::kMtvec, 28));
  code.push_back(Slli(29, 6, 11U));                // t4 = 1 << 11 (mie.MEIE)
  code.push_back(Csrrs(0, prism::csr::kMie, 29));  // mie |= MEIE
  code.push_back(Addi(29, 0, 8));                  // mstatus.MIE = bit 3
  code.push_back(Csrrs(0, prism::csr::kMstatus, 29));

  const size_t wfi_loop_idx = code.size();
  code.push_back(Wfi());
  code.push_back(Jal(0, static_cast<int32_t>((wfi_loop_idx - code.size()) * 4)));

  // Trap handler: read received byte from UART RBR (`t0 + 0`), store to `kDataBase`,
  // and trigger `SifiveTest` poweroff pass.
  const size_t trap_idx = code.size();
  const uint32_t trap_pc = static_cast<uint32_t>(kCodeBase + trap_idx * sizeof(uint32_t));
  code.push_back(Lbu(29, 5, 0));  // t4 = UART RBR
  code.push_back(Sd(29, 8, 0));   // *(uint64_t*)kDataBase = rx_byte
  EmitSifivePoweroffPass(code, 30, 31);

  // Hart 1: spin continuously so sibling hart stays active while Hart 0 sleeps.
  const size_t hart1_spin_idx = code.size();
  code.push_back(Jal(0, 0));

  code[bne_hart1_idx] = Bne(9, 0, static_cast<int32_t>((hart1_spin_idx - bne_hart1_idx) * 4));
  std::vector<uint32_t> load_mtvec;
  EmitLoadAddr32(load_mtvec, 28, trap_pc);
  ASSERT_LE(load_mtvec.size(), 4U);
  for (size_t i = 0; i < load_mtvec.size(); ++i) {
    code[patch_mtvec_idx + i] = load_mtvec[i];
  }

  TempElfFile elf("wfi_stdin_smp", kCodeBase, {{kCodeBase, code}});

  MachineConfig cfg{};
  cfg.boot.kernel_path = elf.Path();
  cfg.platform.ram_mb = 4;
  cfg.platform.num_harts = 2;
  cfg.platform.exec_mode = prism::HostHasJitBackend() ? MachineConfig::ExecMode::JIT
                                                      : MachineConfig::ExecMode::IR_INTERP;
  cfg.runtime.enable_stdin = true;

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
  std::vector<uint32_t> stress_pages(kNumPages * kWordsPerPage, Nop());
  for (uint32_t p = 0; p < kNumPages; ++p) {
    const size_t page_base = static_cast<size_t>(p) * kWordsPerPage;
    for (uint32_t b = 0; b < kBlocksPerPage; ++b) {
      const size_t blk = page_base + static_cast<size_t>(b) * 4U;
      stress_pages[blk + 0U] = Addi(10, 10, 1);    // addi a0, a0, 1
      if (b + 1U < kBlocksPerPage) {
        stress_pages[blk + 1U] = Addi(31, 31, 1);  // addi t6, t6, 1
        stress_pages[blk + 2U] = Jal(0, 8);        // jal x0, +8 (next block on same page)
      } else {
        stress_pages[blk + 1U] = Jalr(0, 1, 0);    // jalr x0, ra, 0 (ret)
      }
    }
  }

  // Dedicated SMC page: initially returns `1`, patched live by Hart 0 to return `7`.
  const uint32_t kPatchedAddiInsn = Addi(10, 0, 7);  // addi a0, x0, 7
  std::vector<uint32_t> smc_page = {
      Addi(10, 0, 1),                                // addi a0, x0, 1
      Jalr(0, 1, 0),                                 // ret
  };

  // Main multi-hart stress driver at `kCodeBase`.
  // Data layout at `kDataBase`:
  //   +0x00: smc_ready (0 -> 1 after Hart 0 patches `kSmcPage`)
  //   +0x08: workers_done (0..4)
  //   +0x10..+0x28: hart_sum[0..3]
  //   +0x30..+0x48: hart_smc_val[0..3]
  //   +0x50: pre_smc_barrier (0..3)
  std::vector<uint32_t> code;
  EmitLoadAddr32(code, 8, static_cast<uint32_t>(kDataBase));          // s0 = kDataBase
  code.push_back(Csrrs(9, prism::csr::kMhartid, 0));                  // s1 = mhartid
  EmitLoadAddr32(code, 18, static_cast<uint32_t>(kStressPagesBase));  // s2 = kStressPagesBase
  EmitLoadAddr32(code, 19, static_cast<uint32_t>(kSmcPage));          // s3 = kSmcPage
  code.push_back(Addi(22, 0, 0));                                     // s6 = 0 (sum)
  code.push_back(Addi(23, 0, static_cast<int32_t>(kNumPages)));       // s7 = 64
  code.push_back(Addi(24, 0, static_cast<int32_t>(kNumRounds)));      // s8 = 3

  // If `mhartid == 3`, branch to `hart3_wfi` (sleeps in WFI across safepoints).
  code.push_back(Addi(5, 0, 3));  // t0 = 3
  const size_t beq_hart3_idx = code.size();
  code.push_back(0);              // Patched: `beq s1, t0, hart3_wfi`

  // Harts 0, 1, 2: first invoke `kSmcPage` before patching so all 3 harts cache
  // the original TB in `SharedTbStore` and their `LocalVaddrCache`.
  code.push_back(Jalr(1, 19, 0));   // jalr ra, s3, 0
  code.push_back(Add(22, 22, 10));  // s6 += a0 (+1)
  code.push_back(Addi(20, 0, 0));   // s4 = 0 (round)

  const size_t round_loop_idx = code.size();
  code.push_back(Addi(21, 0, 0));  // s5 = 0 (page)

  const size_t page_loop_idx = code.size();
  code.push_back(Slli(5, 21, 12U));  // t0 = s5 << 12
  code.push_back(Add(5, 18, 5));     // t0 = s2 + (s5 << 12)
  code.push_back(Addi(10, 0, 0));    // a0 = 0
  code.push_back(Jalr(1, 5, 0));     // jalr ra, t0, 0
  code.push_back(Add(22, 22, 10));   // s6 += a0 (+16)
  code.push_back(Addi(21, 21, 1));   // s5 += 1
  code.push_back(Bne(21, 23, static_cast<int32_t>((page_loop_idx - code.size()) * 4)));

  // After round 0, warm `kSmcPage` into `SharedTbStore` + each hart's
  // `LocalVaddrCache` (in case round 0's 64 KiB flushes evicted it), synchronize
  // Harts 0..2, and perform live cross-hart SMC on `kSmcPage`.
  const size_t bne_skip_smc_idx = code.size();
  code.push_back(0);                                           // Patched: `bne s4, x0, after_smc`

  code.push_back(Jalr(1, 19, 0));                              // Warm `kSmcPage` right before SMC
  code.push_back(Addi(6, 0, 1));                               // t1 = 1
  code.push_back(Addi(7, 8, 0x50));                            // t2 = &pre_smc_barrier
  code.push_back(AmoaddD(0, 7, 6, /*aq=*/true, /*rl=*/true));  // pre_smc_barrier++
  code.push_back(Addi(28, 0, 3));                              // t3 = 3
  const size_t wait_pre_smc_idx = code.size();
  code.push_back(Ld(29, 8, 0x50));                             // t4 = pre_smc_barrier
  code.push_back(Bne(29, 28, static_cast<int32_t>((wait_pre_smc_idx - code.size()) * 4)));

  const size_t bne_not_hart0_smc_idx = code.size();
  code.push_back(0);  // Patched: `bne s1, x0, wait_smc_ready`

  // Hart 0 patches `kSmcPage[0]` to `addi a0, x0, 7` and publishes `smc_ready = 1`.
  EmitLoadAddr32(code, 28, kPatchedAddiInsn);
  code.push_back(Sw(28, 19, 0));  // *(uint32_t*)kSmcPage = addi a0, x0, 7
  code.push_back(FenceRwRw());
  code.push_back(Sd(6, 8, 0));    // smc_ready = 1
  const size_t jal_call_smc_idx = code.size();
  code.push_back(0);              // Patched: `jal x0, call_smc`

  // Harts 1 & 2 wait for `smc_ready != 0`.
  const size_t wait_smc_ready_idx = code.size();
  code.push_back(Ld(29, 8, 0));
  code.push_back(Beq(29, 0, static_cast<int32_t>((wait_smc_ready_idx - code.size()) * 4)));
  code.push_back(FenceRwRw());

  // All 3 harts invoke patched `kSmcPage` and record `hart_smc_val[mhartid]`.
  const size_t call_smc_idx = code.size();
  code.push_back(Jalr(1, 19, 0));   // jalr ra, s3, 0
  code.push_back(Slli(5, 9, 3U));   // t0 = mhartid * 8
  code.push_back(Add(5, 8, 5));     // t0 = kDataBase + mhartid * 8
  code.push_back(Sd(10, 5, 0x30));  // hart_smc_val[mhartid] = a0

  const size_t after_smc_idx = code.size();
  code.push_back(Addi(20, 20, 1));  // s4 += 1
  code.push_back(Bne(20, 24, static_cast<int32_t>((round_loop_idx - code.size()) * 4)));

  // Store `hart_sum[mhartid]` and increment `workers_done`.
  code.push_back(Slli(5, 9, 3U));
  code.push_back(Add(5, 8, 5));
  code.push_back(Sd(22, 5, 0x10));  // hart_sum[mhartid] = s6
  code.push_back(Addi(6, 0, 1));
  code.push_back(Addi(7, 8, 8));    // t2 = &workers_done
  code.push_back(AmoaddD(0, 7, 6, /*aq=*/true, /*rl=*/true));

  const size_t bne_worker_park_idx = code.size();
  code.push_back(0);  // Patched: `bne s1, x0, park_wfi`

  // Hart 0 waits for Harts 0..2 (`workers_done == 3`), wakes Hart 3 via CLINT
  // MSIP[3], waits for `workers_done == 4`, and triggers `SifiveTest` poweroff.
  code.push_back(Addi(28, 0, 3));
  const size_t wait_3_done_idx = code.size();
  code.push_back(Ld(29, 8, 8));
  code.push_back(Bne(29, 28, static_cast<int32_t>((wait_3_done_idx - code.size()) * 4)));

  EmitLoadAddr32(code, 28, static_cast<uint32_t>(prism::Clint::kBaseAddr + 12ULL));
  code.push_back(Sw(6, 28, 0));  // MSIP[3] = 1

  code.push_back(Addi(28, 0, 4));
  const size_t wait_4_done_idx = code.size();
  code.push_back(Ld(29, 8, 8));
  code.push_back(Bne(29, 28, static_cast<int32_t>((wait_4_done_idx - code.size()) * 4)));

  EmitSifivePoweroffPass(code, 30, 31);

  // Hart 3: enable `mie.MSIE`, sleep in `WFI` while Harts 0..2 run repeated
  // safepoint flushes, then wake on MSIP[3], verify patched `kSmcPage`, run
  // one pass over all 64 pages, record results, and signal `workers_done`.
  const size_t hart3_wfi_idx = code.size();
  code.push_back(Addi(5, 0, 8));                  // t0 = mie.MSIE (bit 3)
  code.push_back(Csrrs(0, prism::csr::kMie, 5));  // mie |= MSIE
  EmitLoadAddr32(code, 28, static_cast<uint32_t>(prism::Clint::kBaseAddr + 12ULL));
  const size_t hart3_sleep_idx = code.size();
  code.push_back(Wfi());
  code.push_back(Lw(29, 28, 0));  // lw t4, 0(t3) (MSIP[3])
  code.push_back(Beq(29, 0, static_cast<int32_t>((hart3_sleep_idx - code.size()) * 4)));
  code.push_back(Sw(0, 28, 0));   // MSIP[3] = 0
  code.push_back(FenceRwRw());

  // Call patched `kSmcPage` -> `hart_smc_val[3]`.
  code.push_back(Jalr(1, 19, 0));
  code.push_back(Sd(10, 8, 0x48));

  // Execute 1 pass across all 64 pages -> `hart_sum[3]`.
  code.push_back(Addi(21, 0, 0));
  const size_t hart3_page_loop_idx = code.size();
  code.push_back(Slli(5, 21, 12U));
  code.push_back(Add(5, 18, 5));
  code.push_back(Addi(10, 0, 0));
  code.push_back(Jalr(1, 5, 0));
  code.push_back(Add(22, 22, 10));
  code.push_back(Addi(21, 21, 1));
  code.push_back(Bne(21, 23, static_cast<int32_t>((hart3_page_loop_idx - code.size()) * 4)));

  code.push_back(Sd(22, 8, 0x28));  // hart_sum[3] = s6
  code.push_back(Addi(6, 0, 1));
  code.push_back(Addi(7, 8, 8));
  code.push_back(AmoaddD(0, 7, 6, /*aq=*/true, /*rl=*/true));  // workers_done++

  // Park non-primary harts in `WFI` until Hart 0 shuts down the machine.
  const size_t park_wfi_idx = code.size();
  code.push_back(Wfi());
  code.push_back(Jal(0, -4));

  // Patch forward branches.
  code[beq_hart3_idx] = Beq(9, 5, static_cast<int32_t>((hart3_wfi_idx - beq_hart3_idx) * 4));
  code[bne_skip_smc_idx] = Bne(20, 0, static_cast<int32_t>((after_smc_idx - bne_skip_smc_idx) * 4));
  code[bne_not_hart0_smc_idx] =
      Bne(9, 0, static_cast<int32_t>((wait_smc_ready_idx - bne_not_hart0_smc_idx) * 4));
  code[jal_call_smc_idx] = Jal(0, static_cast<int32_t>((call_smc_idx - jal_call_smc_idx) * 4));
  code[bne_worker_park_idx] =
      Bne(9, 0, static_cast<int32_t>((park_wfi_idx - bne_worker_park_idx) * 4));

  TempElfFile elf("shared_tiny_cache_stress", kCodeBase,
                  {{kCodeBase, code}, {kSmcPage, smc_page}, {kStressPagesBase, stress_pages}});

  MachineConfig cfg{};
  cfg.boot.kernel_path = elf.Path();
  cfg.platform.ram_mb = 8;
  cfg.platform.num_harts = 4;
  cfg.platform.exec_mode = MachineConfig::ExecMode::JIT;
  cfg.runtime.enable_stdin = false;
  cfg.runtime.shared_code_cache_bytes = kTinySharedCacheBytes;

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

  auto emit_mcontrol6 = [&](std::vector<uint32_t>& out, uint8_t dst, uint8_t tmp, uint32_t lo) {
    out.push_back(Addi(dst, 0, 6));
    out.push_back(Slli(dst, dst, 60U));
    out.push_back(Addi(tmp, 0, static_cast<int32_t>(lo)));
    out.push_back(Or(dst, dst, tmp));
  };

  // Shared helper at `kSharedFnPage`:
  //   +0: addi s2, s2, 1     (execute trigger armed here ONLY on Hart 1)
  //   +4: sd   s2, 0(s3)     (store trigger armed at `kSharedDataPage` ONLY on Hart 1)
  //   +8: ret
  const std::vector<uint32_t> shared_fn = {
      Addi(18, 18, 1),
      Sd(18, 19, 0),
      Jalr(0, 1, 0),
  };

  // Per-hart trap handler at `kTrapPage`: increment `s4` (x20), advance `mepc += 4`, `mret`.
  const std::vector<uint32_t> trap_fn = {
      Addi(20, 20, 1), Csrrs(5, prism::csr::kMepc, 0),
      Addi(5, 5, 4),   Csrrw(0, prism::csr::kMepc, 5),
      Mret(),
  };

  std::vector<uint32_t> main_code;
  EmitLoadAddr32(main_code, 8, static_cast<uint32_t>(kDataBase));
  EmitLoadAddr32(main_code, 17, static_cast<uint32_t>(kSharedFnPage));
  EmitLoadAddr32(main_code, 19, static_cast<uint32_t>(kSharedDataPage));
  EmitLoadAddr32(main_code, 5, static_cast<uint32_t>(kTrapPage));
  main_code.push_back(Csrrw(0, prism::csr::kMtvec, 5));
  main_code.push_back(Csrrsi(0, prism::csr::kMstatus, 8U));  // MIE = 1 on both harts
  main_code.push_back(Csrrs(9, prism::csr::kMhartid, 0));

  const size_t bne_hart1_idx = main_code.size();
  main_code.push_back(0);  // Patched below: `bne s1, x0, hart1_entry`

  // Hart 0: run `shared_fn` 64 times with no triggers armed, wait for Hart 1 done, poweroff.
  main_code.push_back(Addi(21, 0, 64));
  const size_t h0_loop_idx = main_code.size();
  main_code.push_back(Jalr(1, 17, 0));
  main_code.push_back(Addi(21, 21, -1));
  main_code.push_back(Bne(21, 0, static_cast<int32_t>((h0_loop_idx - main_code.size()) * 4)));

  // Wait for Hart 1 (`kDataBase + 0` == 1).
  const size_t wait_h1_idx = main_code.size();
  main_code.push_back(Ld(22, 8, 0));
  main_code.push_back(Beq(22, 0, static_cast<int32_t>((wait_h1_idx - main_code.size()) * 4)));
  main_code.push_back(Sd(20, 8, 8));   // hart0 trap count -> kDataBase + 8
  main_code.push_back(Sd(18, 8, 16));  // hart0 exec count -> kDataBase + 16
  EmitSifivePoweroffPass(main_code, 30, 31);

  // Hart 1: arm Trigger 0 (`execute=1` at `kSharedFnPage`) and Trigger 1 (`store=1` at
  // `kSharedDataPage`), call `shared_fn` once -> must take 2 Breakpoint traps!
  const size_t hart1_entry_idx = main_code.size();
  main_code.push_back(Csrrw(0, prism::csr::kTselect, 0));
  main_code.push_back(Csrrw(0, prism::csr::kTdata2, 17));
  emit_mcontrol6(main_code, 5, 6,
                 static_cast<uint32_t>(prism::csr::kMcontrol6M | prism::csr::kMcontrol6Execute));
  main_code.push_back(Csrrw(0, prism::csr::kTdata1, 5));

  main_code.push_back(Addi(5, 0, 1));
  main_code.push_back(Csrrw(0, prism::csr::kTselect, 5));
  main_code.push_back(Csrrw(0, prism::csr::kTdata2, 19));
  emit_mcontrol6(main_code, 5, 6,
                 static_cast<uint32_t>(prism::csr::kMcontrol6M | prism::csr::kMcontrol6Store));
  main_code.push_back(Csrrw(0, prism::csr::kTdata1, 5));

  main_code.push_back(Jalr(1, 17, 0));
  main_code.push_back(Sd(20, 8, 24));  // hart1 trap count -> kDataBase + 24
  main_code.push_back(Sd(18, 8, 32));  // hart1 exec count -> kDataBase + 32 (must be 0!)
  main_code.push_back(Addi(5, 0, 1));
  main_code.push_back(AmoaddD(0, 8, 5, /*aq=*/true, /*rl=*/true));  // hart1_done = 1
  main_code.push_back(Wfi());
  main_code.push_back(Jal(0, -4));

  main_code[bne_hart1_idx] = Bne(9, 0, static_cast<int32_t>((hart1_entry_idx - bne_hart1_idx) * 4));

  TempElfFile elf("smp_sdtrig_isolation", kCodeBase,
                  {{kCodeBase, main_code}, {kSharedFnPage, shared_fn}, {kTrapPage, trap_fn}});

  MachineConfig cfg{};
  cfg.boot.kernel_path = elf.Path();
  cfg.platform.ram_mb = 4;
  cfg.platform.num_harts = 2;
  cfg.platform.exec_mode = MachineConfig::ExecMode::JIT;
  cfg.runtime.enable_stdin = false;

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
