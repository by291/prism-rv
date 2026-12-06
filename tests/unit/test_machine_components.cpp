// =============================================================================
// tests/unit/test_machine_components.cpp — Unit Tests for Machine Sub-Components
// =============================================================================

#include <gtest/gtest.h>

#include <unistd.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

#include "core/cpu_state.hpp"
#include "core/csr.hpp"
#include "core/isa_config.hpp"
#include "core/runtime_helpers.hpp"
#include "devices/virt_map.hpp"
#include "ir/ir_op.hpp"
#include "machine/host_console.hpp"
#include "machine/virt_board.hpp"
#include "mmu/mmu.hpp"
#include "mmu/soft_tlb.hpp"

namespace {

using prism::ConsolePollResult;
using prism::HostConsole;

TEST(MachineComponentsTest, HostConsoleEscapeSequenceAndPassthroughBehavior) {
  HostConsole console(/*enable_stdin=*/true, /*stdin_fd=*/-1);
  std::string received;
  auto sink = [&](uint8_t b) { received.push_back(static_cast<char>(b)); };

  // 1. Non-TTY mode forwards every byte verbatim, including `0x01 'x'`.
  const std::array<uint8_t, 4> raw_seq{'a', 0x01U, 'x', 'b'};
  EXPECT_FALSE(console.ProcessInputBytes(raw_seq, /*tty_active=*/false, sink));
  EXPECT_EQ(received, std::string("a\x01xb", 4));
  received.clear();

  // 2. TTY mode: `Ctrl-A Ctrl-A` forwards a single literal `0x01`.
  const std::array<uint8_t, 2> double_ctrl_a{0x01U, 0x01U};
  EXPECT_FALSE(console.ProcessInputBytes(double_ctrl_a, /*tty_active=*/true, sink));
  EXPECT_EQ(received, std::string("\x01", 1));
  received.clear();

  // 3. TTY mode: `Ctrl-A <other>` forwards both `0x01` and `<other>`, even
  //    when split across consecutive read chunks.
  const std::array<uint8_t, 1> just_ctrl_a{0x01U};
  const std::array<uint8_t, 1> letter_z{'z'};
  EXPECT_FALSE(console.ProcessInputBytes(just_ctrl_a, /*tty_active=*/true, sink));
  EXPECT_TRUE(received.empty());
  EXPECT_FALSE(console.ProcessInputBytes(letter_z, /*tty_active=*/true, sink));
  EXPECT_EQ(received, std::string("\x01z", 2));
  received.clear();

  // 4. TTY mode: `Ctrl-A x` and `Ctrl-A X` both request clean emulator exit.
  const std::array<uint8_t, 2> exit_lower{0x01U, 'x'};
  EXPECT_TRUE(console.ProcessInputBytes(exit_lower, /*tty_active=*/true, sink));
  EXPECT_TRUE(received.empty());

  const std::array<uint8_t, 2> exit_upper{0x01U, 'X'};
  EXPECT_TRUE(console.ProcessInputBytes(exit_upper, /*tty_active=*/true, sink));
  EXPECT_TRUE(received.empty());

  // 5. Test-injected interrupt sets `SigintReceived()` and resets on `ResetRunState()`.
  EXPECT_FALSE(console.SigintReceived());
  console.TriggerInterruptForTest();
  EXPECT_TRUE(console.SigintReceived());
  console.ResetRunState();
  EXPECT_FALSE(console.SigintReceived());
}

TEST(MachineComponentsTest, HostConsolePollWithExtraFdAndEofHandling) {
  int stdin_pipe[2] = {-1, -1};
  int extra_pipe[2] = {-1, -1};
  ASSERT_EQ(::pipe(stdin_pipe), 0);
  ASSERT_EQ(::pipe(extra_pipe), 0);

  struct PipeGuard {
    int fds[4];
    ~PipeGuard() {
      for (int fd : fds) {
        if (fd >= 0) {
          ::close(fd);
        }
      }
    }
  } guard{{stdin_pipe[0], stdin_pipe[1], extra_pipe[0], extra_pipe[1]}};

  HostConsole console(/*enable_stdin=*/true, stdin_pipe[0]);
  auto session = console.BeginSession();
  EXPECT_FALSE(session.TtyActive());
  EXPECT_TRUE(console.CanPollStdin());

  // Write to both pipes and verify one multiplexed poll sees both sources.
  const char stdin_msg[] = "hi";
  const char extra_msg[] = "!";
  ASSERT_EQ(::write(stdin_pipe[1], stdin_msg, 2), 2);
  ASSERT_EQ(::write(extra_pipe[1], extra_msg, 1), 1);

  std::string received;
  const ConsolePollResult res =
      console.PollWithExtraFd(extra_pipe[0], /*timeout_ms=*/50,
                              [&](uint8_t b) { received.push_back(static_cast<char>(b)); });
  EXPECT_FALSE(res.exit_requested);
  EXPECT_TRUE(res.extra_fd_ready);
  EXPECT_TRUE(res.rx_received);
  EXPECT_EQ(received, "hi");

  // Closing the write end of stdin pipe triggers EOF on the next poll.
  ::close(stdin_pipe[1]);
  guard.fds[1] = -1;
  EXPECT_FALSE(console.PollStdin(/*timeout_ms=*/50, [&](uint8_t) {}));
  EXPECT_FALSE(console.CanPollStdin());
}

TEST(MachineComponentsTest, VirtBoardRegistersVirtMapDevicesAndSyncsIrqLines) {
  std::atomic<bool> stop_flag{false};
  int exit_code = -1;
  std::string uart_out;

  prism::VirtBoardConfig cfg{};
  cfg.ram_mb = 4;
  cfg.num_harts = 2U;
  cfg.isa = prism::IsaConfig::Parse("rv64gc_zicntr_sstc").Value();
  cfg.uart_tx_callback = [&](uint8_t b) { uart_out.push_back(static_cast<char>(b)); };
  cfg.on_poweroff = [&](int code) {
    exit_code = code;
    stop_flag.store(true, std::memory_order_release);
  };

  auto board_res = prism::VirtBoard::Create(cfg);
  ASSERT_TRUE(board_res.IsOk()) << board_res.GetStatus().Message();
  prism::VirtBoard& board = *board_res.Value();

  EXPECT_EQ(board.Bus().DramBase(), prism::virt_map::kDramBase);
  EXPECT_EQ(board.Bus().DramSize(), 4ULL * 1024ULL * 1024ULL);

  // UART TX via physical bus routes to the configured callback.
  ASSERT_TRUE(board.Bus().WritePhys(prism::virt_map::kUartBase, 1U, 'Z'));
  EXPECT_EQ(uart_out, "Z");

  // CLINT `msip[1]` and PLIC S-mode IRQ propagate through `SyncHartIrqLines`.
  prism::CsrBank csrs(cfg.isa);
  ASSERT_TRUE(board.Bus().WritePhys(prism::virt_map::kClintBase + 4ULL, 4U, 1ULL));
  board.SyncHartIrqLines(1U, csrs);
  EXPECT_NE(csrs.EffectiveMip() & prism::csr::kIrqMsip, 0ULL);

  // `HelperStoreSlow` writing `SifiveTest` zeros `cpu.exec_budget` via `RuntimeEnv::stop_requested`
  // (without any global thread-local variables).
  prism::SoftTlb tlb;
  prism::Mmu mmu(board.Bus(), tlb);
  prism::CpuState cpu{};
  prism::RuntimeEnv env{};
  env.csrs = &csrs;
  env.mmu = &mmu;
  env.tlb = &tlb;
  env.bus = &board.Bus();
  env.stop_requested = &stop_flag;
  cpu.machine_ptr = &env;
  cpu.priv = prism::PrivMode::MACHINE;
  cpu.exec_budget = 100;

  (void)prism::HelperStoreSlow(&cpu, prism::virt_map::kSifiveTestBase,
                               prism::virt_map::kSifiveFinisherPass,
                               prism::PackMemArg(prism::MemWidth::U32, 1U), 0x8000'0000ULL);
  EXPECT_TRUE(stop_flag.load(std::memory_order_acquire));
  EXPECT_EQ(exit_code, 0);
  EXPECT_EQ(cpu.exec_budget, 0);
}

}  // namespace
