// =============================================================================
// tests/unit/test_machine_components.cpp — Unit Tests for Machine Sub-Components
// =============================================================================

#include <gtest/gtest.h>

#include <fcntl.h>
#include <sys/ioctl.h>
#include <termios.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#include "common/wait_helpers.hpp"
#include "core/cpu_state.hpp"
#include "core/csr.hpp"
#include "core/isa_config.hpp"
#include "core/runtime_helpers.hpp"
#include "core/virt_map.hpp"
#include "devices/async_io_pool.hpp"
#include "devices/net_backend.hpp"
#include "devices/virtio_blk.hpp"
#include "devices/virtio_fs.hpp"
#include "devices/virtio_mmio.hpp"
#include "devices/virtio_net.hpp"
#include "fs/fuse_protocol.hpp"
#include "fs/fuse_server.hpp"
#include "io/io_event_loop.hpp"
#include "ir/ir_op.hpp"
#include "jit/jit_target.hpp"
#include "machine/execution_engine.hpp"
#include "machine/gdb_adapter.hpp"
#include "machine/hart_context.hpp"
#include "machine/host_console.hpp"
#include "machine/smp_coordinator.hpp"
#include "machine/virt_board.hpp"
#include "mmu/mmu.hpp"
#include "mmu/soft_tlb.hpp"

namespace {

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

  // 4b. TTY mode: `Ctrl+C` (`0x03`), `Ctrl+Z` (`0x1A`), and `Ctrl+\` (`0x1C`)
  //     pass straight through to guest jobs, while `Ctrl-A h` does not forward or exit.
  const std::array<uint8_t, 5> job_ctrl_and_help{0x03U, 0x1AU, 0x1CU, 0x01U, 'h'};
  EXPECT_FALSE(console.ProcessInputBytes(job_ctrl_and_help, /*tty_active=*/true, sink));
  EXPECT_EQ(received, std::string("\x03\x1A\x1C", 3));
  received.clear();

  // 5. Test-injected interrupt sets `SigintReceived()` and resets on `ResetRunState()`.
  EXPECT_FALSE(console.SigintReceived());
  console.TriggerInterruptForTest();
  EXPECT_TRUE(console.SigintReceived());
  console.ResetRunState();
  EXPECT_FALSE(console.SigintReceived());
}

TEST(MachineComponentsTest, HostConsoleEventLoopAttachmentAndEofHandling) {
  int stdin_pipe[2] = {-1, -1};
  ASSERT_EQ(::pipe(stdin_pipe), 0);

  struct PipeGuard {
    int fds[2];
    ~PipeGuard() {
      for (int fd : fds) {
        if (fd >= 0) {
          ::close(fd);
        }
      }
    }
  } guard{{stdin_pipe[0], stdin_pipe[1]}};

  auto loop_res = prism::IoEventLoop::Create();
  ASSERT_TRUE(loop_res.IsOk()) << loop_res.GetStatus().Message();
  prism::IoEventLoop& loop = *loop_res.Value();

  HostConsole console(/*enable_stdin=*/true, stdin_pipe[0]);
  auto session = console.BeginSession();
  EXPECT_FALSE(session.TtyActive());
  EXPECT_TRUE(console.CanPollStdin());

  std::string received;
  bool exit_requested = false;
  bool eof_notified = false;
  console.AttachToEventLoop(
      loop, [&](uint8_t b) { received.push_back(static_cast<char>(b)); },
      [&]() { exit_requested = true; }, [&]() { eof_notified = true; });
  EXPECT_TRUE(loop.HasActiveFdWatches());

  // Writing bytes to the pipe delivers them via `IoEventLoop::PollOnce`.
  const char stdin_msg[] = "hi";
  ASSERT_EQ(::write(stdin_pipe[1], stdin_msg, 2), 2);
  EXPECT_EQ(loop.PollOnce(/*timeout_ms=*/50), 1U);
  EXPECT_FALSE(exit_requested);
  EXPECT_FALSE(eof_notified);
  EXPECT_EQ(received, "hi");

  // Closing the write end of stdin pipe triggers EOF, detaches the watch, and
  // invokes `on_eof_notify` so parked WFI harts wake immediately.
  ::close(stdin_pipe[1]);
  guard.fds[1] = -1;
  EXPECT_EQ(loop.PollOnce(/*timeout_ms=*/50), 1U);
  EXPECT_FALSE(console.CanPollStdin());
  EXPECT_TRUE(eof_notified);
  EXPECT_FALSE(loop.HasActiveFdWatches());

  console.DetachFromEventLoop();
}

TEST(HostConsoleTest, RegularFileAndDevNullStdinDrainToEofCleanly) {
  auto loop_res = prism::IoEventLoop::Create();
  ASSERT_TRUE(loop_res.IsOk()) << loop_res.GetStatus().Message();
  prism::IoEventLoop& loop = *loop_res.Value();
  ASSERT_TRUE(loop.Start().IsOk());

  // 1. Regular file exceeding one 64-byte read chunk drains completely via
  //    posted steps and triggers EOF cleanly on both macOS and Linux.
  std::string file_tmpl = (std::filesystem::temp_directory_path() / "prism_hc_reg_XXXXXX").string();
  const int reg_fd = ::mkstemp(file_tmpl.data());
  ASSERT_GE(reg_fd, 0);

  struct FileGuard {
    int fd;
    std::string path;
    ~FileGuard() {
      if (fd >= 0) {
        ::close(fd);
      }
      std::error_code ec;
      std::filesystem::remove(path, ec);
    }
  } reg_guard{reg_fd, file_tmpl};

  const std::string payload = "hi\n" + std::string(140U, 'Z') + "end\n";
  ASSERT_EQ(::write(reg_fd, payload.data(), payload.size()), static_cast<ssize_t>(payload.size()));
  ASSERT_EQ(::lseek(reg_fd, 0, SEEK_SET), 0);

  {
    HostConsole console(/*enable_stdin=*/true, reg_fd);
    auto session = console.BeginSession();
    EXPECT_FALSE(session.TtyActive());

    std::mutex rx_mu;
    std::string received;
    std::atomic<bool> eof_notified{false};

    console.AttachToEventLoop(
        loop,
        [&](uint8_t b) {
          std::lock_guard<std::mutex> lock(rx_mu);
          received.push_back(static_cast<char>(b));
        },
        []() {}, [&]() { eof_notified.store(true, std::memory_order_release); });

    EXPECT_TRUE(
        prism::test::WaitUntil([&]() { return eof_notified.load(std::memory_order_acquire); }));
    EXPECT_FALSE(console.CanPollStdin());

    {
      std::lock_guard<std::mutex> lock(rx_mu);
      EXPECT_EQ(received, payload);
    }

    console.DetachFromEventLoop();
  }

  // 2. `/dev/null` is rejected by `kqueue`/`epoll` (`uv_poll_init` fails); the
  //    fallback drain helper observes immediate EOF cleanly without hanging.
  const int null_fd = ::open("/dev/null", O_RDONLY);
  ASSERT_GE(null_fd, 0);

  struct FdGuard {
    int fd;
    ~FdGuard() {
      if (fd >= 0) {
        ::close(fd);
      }
    }
  } null_guard{null_fd};

  {
    HostConsole console(/*enable_stdin=*/true, null_fd);
    auto session = console.BeginSession();
    EXPECT_FALSE(session.TtyActive());

    std::atomic<int> rx_count{0};
    std::atomic<bool> eof_notified{false};

    console.AttachToEventLoop(
        loop, [&](uint8_t) { rx_count.fetch_add(1, std::memory_order_relaxed); }, []() {},
        [&]() { eof_notified.store(true, std::memory_order_release); });

    EXPECT_TRUE(
        prism::test::WaitUntil([&]() { return eof_notified.load(std::memory_order_acquire); }));
    EXPECT_FALSE(console.CanPollStdin());
    EXPECT_EQ(rx_count.load(std::memory_order_acquire), 0);

    console.DetachFromEventLoop();
  }

  loop.Stop();
}

TEST(HostConsoleTest, SessionRestoresOriginalStdinStatusFlags) {
  int stdin_pipe[2] = {-1, -1};
  ASSERT_EQ(::pipe(stdin_pipe), 0);

  struct PipeGuard {
    int fds[2];
    ~PipeGuard() {
      for (int fd : fds) {
        if (fd >= 0) {
          ::close(fd);
        }
      }
    }
  } guard{{stdin_pipe[0], stdin_pipe[1]}};

  const int initial_flags = ::fcntl(stdin_pipe[0], F_GETFL, 0);
  ASSERT_GE(initial_flags, 0);
  ASSERT_EQ(initial_flags & O_NONBLOCK, 0);

  auto loop_res = prism::IoEventLoop::Create();
  ASSERT_TRUE(loop_res.IsOk()) << loop_res.GetStatus().Message();
  prism::IoEventLoop& loop = *loop_res.Value();

  HostConsole console(/*enable_stdin=*/true, stdin_pipe[0]);
  {
    auto session = console.BeginSession();
    console.AttachToEventLoop(loop, [](uint8_t) {}, []() {}, []() {});

    // `uv_poll_init` inside `IoEventLoop::AddFd` flips `O_NONBLOCK` on the fd.
    const int attached_flags = ::fcntl(stdin_pipe[0], F_GETFL, 0);
    ASSERT_GE(attached_flags, 0);
    EXPECT_NE(attached_flags & O_NONBLOCK, 0);

    console.DetachFromEventLoop();
  }

  // Exiting `HostConsole::Session` must restore the original status flags so
  // `O_NONBLOCK` never leaks back to the host shell or parent process.
  const int restored_flags = ::fcntl(stdin_pipe[0], F_GETFL, 0);
  ASSERT_GE(restored_flags, 0);
  EXPECT_EQ(restored_flags & O_NONBLOCK, 0);
}

TEST(HostConsoleTest, ConcurrentDetachAndEofAreRaceFree) {
  auto loop_res = prism::IoEventLoop::Create();
  ASSERT_TRUE(loop_res.IsOk()) << loop_res.GetStatus().Message();
  prism::IoEventLoop& loop = *loop_res.Value();
  ASSERT_TRUE(loop.Start().IsOk());

  // 1. Race pipe EOF on the I/O thread against `DetachFromEventLoop()` and
  //    immediate `HostConsole` destruction while `loop` keeps running.
  for (int iter = 0; iter < 30; ++iter) {
    int pipe_fds[2] = {-1, -1};
    ASSERT_EQ(::pipe(pipe_fds), 0);

    std::atomic<int> rx_count{0};
    std::atomic<int> eof_count{0};
    auto console = std::make_unique<HostConsole>(/*enable_stdin=*/true, pipe_fds[0]);
    auto session = console->BeginSession();

    console->AttachToEventLoop(
        loop, [&](uint8_t) { rx_count.fetch_add(1, std::memory_order_relaxed); }, []() {},
        [&]() { eof_count.fetch_add(1, std::memory_order_relaxed); });

    std::atomic<bool> go{false};
    std::thread eof_thread([&]() {
      while (!go.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      if ((iter % 2) == 0) {
        const char ch = 'a';
        const ssize_t n = ::write(pipe_fds[1], &ch, 1);
        (void)n;
      }
      ::close(pipe_fds[1]);
      pipe_fds[1] = -1;
    });

    std::thread detach_thread([&]() {
      while (!go.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      console->DetachFromEventLoop();
    });

    go.store(true, std::memory_order_release);
    eof_thread.join();
    detach_thread.join();

    // Destroy `HostConsole` immediately while the background loop is still
    // running to catch any missing teardown barrier under ASan/TSan.
    {
      auto release_session = std::move(session);
    }
    console.reset();
    ::close(pipe_fds[0]);
  }

  // 2. Also race posted regular-file chunk draining against `DetachFromEventLoop()`
  //    and immediate `HostConsole` destruction.
  std::string file_tmpl =
      (std::filesystem::temp_directory_path() / "prism_hc_race_XXXXXX").string();
  const int reg_fd = ::mkstemp(file_tmpl.data());
  ASSERT_GE(reg_fd, 0);

  struct FileGuard {
    int fd;
    std::string path;
    ~FileGuard() {
      if (fd >= 0) {
        ::close(fd);
      }
      std::error_code ec;
      std::filesystem::remove(path, ec);
    }
  } reg_guard{reg_fd, file_tmpl};

  const std::string bulk(4096U, 'R');
  ASSERT_EQ(::write(reg_fd, bulk.data(), bulk.size()), static_cast<ssize_t>(bulk.size()));

  for (int iter = 0; iter < 10; ++iter) {
    ASSERT_EQ(::lseek(reg_fd, 0, SEEK_SET), 0);

    std::atomic<int> rx_count{0};
    auto console = std::make_unique<HostConsole>(/*enable_stdin=*/true, reg_fd);
    console->AttachToEventLoop(
        loop, [&](uint8_t) { rx_count.fetch_add(1, std::memory_order_relaxed); }, []() {}, []() {});
    console->DetachFromEventLoop();
    console.reset();
  }

  // Synchronize with the loop thread so any cancelled posted chunks have drained
  // harmlessly without touching the destroyed `HostConsole` instances.
  loop.RunOnLoopSync([]() {});
  loop.Stop();
}

TEST(HostConsoleTest, TtySessionSignalsAndRawModeLifecycle) {
  int master_fd = ::posix_openpt(O_RDWR | O_NOCTTY);
  if (master_fd < 0) {
    GTEST_SKIP() << "PTY allocation unavailable in current environment";
  }

  int slave_fd = -1;
  struct PtyGuard {
    int& master;
    int& slave;
    ~PtyGuard() {
      if (slave >= 0) {
        ::close(slave);
      }
      if (master >= 0) {
        ::close(master);
      }
    }
  } pty_guard{master_fd, slave_fd};

  if (::grantpt(master_fd) != 0 || ::unlockpt(master_fd) != 0) {
    GTEST_SKIP() << "PTY grantpt/unlockpt unavailable in current environment";
  }
  const char* slave_name = ::ptsname(master_fd);
  if (slave_name == nullptr) {
    GTEST_SKIP() << "PTY ptsname unavailable in current environment";
  }
  slave_fd = ::open(slave_name, O_RDWR | O_NOCTTY);
  if (slave_fd < 0 || ::isatty(slave_fd) != 1) {
    GTEST_SKIP() << "PTY slave open unavailable in current environment";
  }

  struct winsize ws{};
  ws.ws_col = 132U;
  ws.ws_row = 43U;
  ASSERT_EQ(::ioctl(master_fd, TIOCSWINSZ, &ws), 0);

  struct termios orig_termios{};
  ASSERT_EQ(::tcgetattr(slave_fd, &orig_termios), 0);
  const int orig_fl = ::fcntl(slave_fd, F_GETFL, 0);
  ASSERT_GE(orig_fl, 0);

  auto loop_res = prism::IoEventLoop::Create();
  ASSERT_TRUE(loop_res.IsOk()) << loop_res.GetStatus().Message();
  prism::IoEventLoop& loop = *loop_res.Value();
  ASSERT_TRUE(loop.Start().IsOk());

  HostConsole console(/*enable_stdin=*/true, slave_fd);
  {
    auto session = console.BeginSession();
    ASSERT_TRUE(session.TtyActive());
    EXPECT_TRUE(console.TtyActive());

    // Raw mode clears `ICANON | ECHO | ISIG` and `IXON` while preserving `OPOST`.
    struct termios raw_termios{};
    ASSERT_EQ(::tcgetattr(slave_fd, &raw_termios), 0);
    EXPECT_EQ(raw_termios.c_lflag & static_cast<tcflag_t>(ICANON | ECHO | ISIG), 0U);
    EXPECT_EQ(raw_termios.c_iflag & static_cast<tcflag_t>(IXON), 0U);
    EXPECT_EQ(raw_termios.c_oflag & static_cast<tcflag_t>(OPOST),
              orig_termios.c_oflag & static_cast<tcflag_t>(OPOST));

    std::atomic<uint16_t> resized_cols{0U};
    std::atomic<uint16_t> resized_rows{0U};
    std::atomic<bool> exit_requested{false};
    std::atomic<int> wake_count{0};

    console.AttachToEventLoop(
        loop, [](uint8_t) {}, [&]() { exit_requested.store(true, std::memory_order_release); },
        [&]() { wake_count.fetch_add(1, std::memory_order_acq_rel); },
        [&](uint16_t cols, uint16_t rows) {
          resized_cols.store(cols, std::memory_order_release);
          resized_rows.store(rows, std::memory_order_release);
        });

    // 1. `SIGWINCH` routes through `IoEventLoop::AddSignal` to `on_resize`.
    ASSERT_EQ(::raise(SIGWINCH), 0);
    EXPECT_TRUE(prism::test::WaitUntil(
        [&]() { return resized_cols.load(std::memory_order_acquire) == 132U; }));
    EXPECT_EQ(resized_rows.load(std::memory_order_acquire), 43U);

    // 2. `SIGINT` sets per-instance `SigintReceived()` and wakes via `on_eof_notify`.
    EXPECT_FALSE(console.SigintReceived());
    ASSERT_EQ(::raise(SIGINT), 0);
    EXPECT_TRUE(prism::test::WaitUntil([&]() {
      return console.SigintReceived() && wake_count.load(std::memory_order_acquire) >= 1;
    }));

    // 3. `Ctrl-A x` on the interactive TTY invokes `on_exit_requested`.
    const std::array<uint8_t, 2> ctrl_a_x{0x01U, 'x'};
    ASSERT_EQ(::write(master_fd, ctrl_a_x.data(), ctrl_a_x.size()), 2);
    EXPECT_TRUE(
        prism::test::WaitUntil([&]() { return exit_requested.load(std::memory_order_acquire); }));

    console.DetachFromEventLoop();
  }

  // Session destruction restores original `termios` and `F_GETFL` flags.
  EXPECT_FALSE(console.TtyActive());
  struct termios restored_termios{};
  ASSERT_EQ(::tcgetattr(slave_fd, &restored_termios), 0);
  EXPECT_EQ(restored_termios.c_lflag, orig_termios.c_lflag);
  EXPECT_EQ(restored_termios.c_iflag, orig_termios.c_iflag);
  EXPECT_EQ(::fcntl(slave_fd, F_GETFL, 0) & O_NONBLOCK, orig_fl & O_NONBLOCK);

  loop.Stop();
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

TEST(MachineComponentsTest, SmpCoordinatorSmcQueueAndUnifiedWfiHandling) {
  const prism::IsaConfig isa = prism::IsaConfig::Parse("rv64gc_zicntr_sstc").Value();
  const prism::RuntimeHelperTable helpers = prism::MakeDefaultRuntimeHelpers();

  prism::VirtBoardConfig bcfg{};
  bcfg.ram_mb = 4;
  bcfg.num_harts = 2U;
  bcfg.isa = isa;
  auto board_res = prism::VirtBoard::Create(bcfg);
  ASSERT_TRUE(board_res.IsOk()) << board_res.GetStatus().Message();
  prism::VirtBoard& board = *board_res.Value();

  HostConsole console(/*enable_stdin=*/false, /*stdin_fd=*/-1);
  std::vector<std::unique_ptr<prism::HartContext>> harts;
  harts.push_back(std::make_unique<prism::HartContext>(0U, isa, helpers, board.Bus(), nullptr,
                                                       /*smp_mode=*/true));
  harts.push_back(std::make_unique<prism::HartContext>(1U, isa, helpers, board.Bus(), nullptr,
                                                       /*smp_mode=*/true));

  prism::SmpCoordinator smp(board, isa, harts, console, /*logger=*/nullptr);

  // 1. Mark code page on both harts, broadcast from hart 0: hart 0 invalidates
  //    synchronously while hart 1 receives a queued remote SMC entry.
  const prism::Addr code_page = prism::virt_map::kDramBase;
  smp.MarkHartCodePage(*harts[0], code_page);
  smp.MarkHartCodePage(*harts[1], code_page);
  EXPECT_EQ(board.Bus().CodePageHartMask(code_page), 0x3U);

  harts[0]->cpu.exec_budget = 100;
  harts[1]->cpu.exec_budget = 100;
  smp.BroadcastCodePageWrite(code_page + 16ULL, /*origin_hart_id=*/0);
  EXPECT_EQ(board.Bus().CodePageHartMask(code_page), 0x2U);
  EXPECT_EQ(harts[0]->cpu.exec_budget, 0);
  EXPECT_TRUE(harts[1]->has_pending_smc.load(std::memory_order_acquire));
  EXPECT_EQ(harts[1]->cpu.exec_budget, 100);  // Remote hart's budget untouched!

  smp.DrainPendingSmc(*harts[1]);
  EXPECT_FALSE(harts[1]->has_pending_smc.load(std::memory_order_acquire));
  EXPECT_EQ(board.Bus().CodePageHartMask(code_page), 0U);
  EXPECT_EQ(harts[1]->cpu.exec_budget, 0);

  // 2. First caller wins `RequestStop(exit_code)`.
  smp.RequestStop(42);
  smp.RequestStop(99);
  EXPECT_TRUE(smp.StopRequested());
  EXPECT_EQ(smp.FinalExitCode(), 42);
  smp.ResetRunState();
  EXPECT_FALSE(smp.StopRequested());

  // 3. Single-hart unified `HandleWfiIdle`: advances virtual CLINT to armed `mtimecmp`.
  harts.pop_back();
  harts[0]->env.wfi_requested = true;
  ASSERT_TRUE(
      harts[0]
          ->csrs.DebugWriteWithChanges(prism::csr::kMie, harts[0]->cpu, prism::csr::kIrqMtip)
          .ok);
  ASSERT_TRUE(board.Bus().WritePhys(prism::virt_map::kClintBase + prism::Clint::kMtimecmpOffset, 8U,
                                    500ULL));

  const prism::WfiOutcome outcome = smp.HandleWfiIdle(*harts[0]);
  EXPECT_TRUE(outcome.keep_running);
  EXPECT_FALSE(outcome.external_wake);
  EXPECT_FALSE(harts[0]->env.wfi_requested);
  EXPECT_GE(board.ClintDev().Mtime(), 500ULL);
}

TEST(MachineComponentsTest, ExecutionEngineIrAndJitStepAndBreakpoints) {
  const prism::IsaConfig isa = prism::IsaConfig::Parse("rv64gc_zicntr_sstc").Value();
  const prism::RuntimeHelperTable helpers = prism::MakeDefaultRuntimeHelpers();

  prism::VirtBoardConfig bcfg{};
  bcfg.ram_mb = 4;
  bcfg.num_harts = 1U;
  bcfg.isa = isa;
  auto board_res = prism::VirtBoard::Create(bcfg);
  ASSERT_TRUE(board_res.IsOk()) << board_res.GetStatus().Message();
  prism::VirtBoard& board = *board_res.Value();

  // Write two `addi` instructions at `kDramBase`:
  //   0x8000_0000: addi x10, x0, 7   (0x00700513)
  //   0x8000_0004: addi x11, x10, 5  (0x00550593)
  const std::array<uint32_t, 2> insns = {0x00700513U, 0x00550593U};
  uint8_t* dram = board.Bus().DramHostPtr(prism::virt_map::kDramBase, sizeof(insns));
  ASSERT_NE(dram, nullptr);
  std::memcpy(dram, insns.data(), sizeof(insns));

  std::vector<std::unique_ptr<prism::HartContext>> harts;
  harts.push_back(std::make_unique<prism::HartContext>(0U, isa, helpers, board.Bus(), nullptr,
                                                       /*smp_mode=*/false));
  prism::HartContext& hart = *harts[0];
  hart.cpu.pc = prism::virt_map::kDramBase;
  hart.cpu.priv = prism::PrivMode::MACHINE;
  hart.cpu.tlb_ptr = hart.tlb.Data();
  hart.cpu.machine_ptr = &hart.env;
  hart.env.csrs = &hart.csrs;
  hart.env.mmu = &hart.mmu;
  hart.env.tlb = &hart.tlb;
  hart.env.bus = &board.Bus();
  hart.env.stats = &hart.stats;

  prism::ExecutionOptions opts{};
  opts.code_cache_bytes = 2ULL * 1024ULL * 1024ULL;
  prism::ExecutionCallbacks cbs{};

  // Helper that resets guest registers/PC and verifies breakpoint stop + single-step.
  // `IrInterpExecutionEngine::RunSlice` runs one TB (stopping right before the
  // breakpoint with `pc == kDramBase + 4`), while `JitExecutionEngine::RunSlice`
  // loops hops internally and reports `hit_breakpoint == true`.
  auto verify_engine = [&](std::unique_ptr<prism::ExecutionEngine> engine, bool expect_hit_bp) {
    hart.cpu.pc = prism::virt_map::kDramBase;
    hart.cpu.gpr[10] = 0ULL;
    hart.cpu.gpr[11] = 0ULL;
    hart.engine = std::move(engine);

    prism::MachineGdbAdapter gdb_adapter(harts, isa, [&]() { hart.engine->FlushAll(hart); });
    EXPECT_FALSE(gdb_adapter.CsrList().empty());
    EXPECT_TRUE(gdb_adapter.AddBreakpoint(prism::virt_map::kDramBase + 4ULL, /*is_hw=*/false));
    EXPECT_EQ(gdb_adapter.BreakpointStopReason(prism::virt_map::kDramBase + 4ULL),
              prism::GdbStopReason::SW_BREAK);

    auto slice_res = hart.engine->RunSlice(hart, 64ULL, &gdb_adapter.AllBreakpoints());
    ASSERT_TRUE(slice_res.IsOk()) << slice_res.GetStatus().Message();
    if (expect_hit_bp) {
      EXPECT_TRUE(slice_res.Value().hit_breakpoint);
    }
    EXPECT_EQ(hart.cpu.gpr[10], 7ULL);
    EXPECT_EQ(hart.cpu.gpr[11], 0ULL);
    EXPECT_EQ(hart.cpu.pc, prism::virt_map::kDramBase + 4ULL);

    // Single-stepping executes instruction 1 via shared IR without polluting JIT caches.
    hart.engine->StepOne(hart, &gdb_adapter.AllBreakpoints());
    EXPECT_EQ(hart.cpu.gpr[11], 12ULL);
    EXPECT_EQ(hart.cpu.pc, prism::virt_map::kDramBase + 8ULL);
  };

  // Always exercise the reference flat-IR execution engine on every host ISA.
  verify_engine(prism::CreateIrInterpExecutionEngine(opts), /*expect_hit_bp=*/false);

  // Exercise the native JIT execution engine when supported on this host ISA,
  // or verify `CreateJitExecutionEngine` fails cleanly with `UNIMPLEMENTED`.
  auto jit_res = prism::CreateJitExecutionEngine(hart, isa, board.Bus(), helpers, opts, cbs);
  if (prism::HostHasJitBackend()) {
    ASSERT_TRUE(jit_res.IsOk()) << jit_res.GetStatus().Message();
    verify_engine(std::move(jit_res).Value(), /*expect_hit_bp=*/true);
  } else {
    ASSERT_FALSE(jit_res.IsOk());
    EXPECT_EQ(jit_res.GetStatus().Code(), prism::ErrorCode::UNIMPLEMENTED);
  }
}

TEST(MachineComponentsTest, IrInterpRunSliceHonorsSliceBudget) {
  const prism::IsaConfig isa = prism::IsaConfig::Parse("rv64gc_zicntr_sstc").Value();
  const prism::RuntimeHelperTable helpers = prism::MakeDefaultRuntimeHelpers();

  prism::VirtBoardConfig bcfg{};
  bcfg.ram_mb = 4;
  bcfg.num_harts = 1U;
  bcfg.isa = isa;
  auto board_res = prism::VirtBoard::Create(bcfg);
  ASSERT_TRUE(board_res.IsOk()) << board_res.GetStatus().Message();
  prism::VirtBoard& board = *board_res.Value();

  // Place a 10-instruction linear RV64 sequence in DRAM:
  //   9x `addi x10, x10, 1` (`0x00150513`) followed by `jal x0, 0` (`0x0000006f`)
  // so an unlimited single-TB run terminates cleanly after all 10 instructions.
  constexpr uint32_t kAddiX10One = 0x00150513U;
  constexpr uint32_t kJalSelf = 0x0000006fU;
  const std::array<uint32_t, 10> insns = {
      kAddiX10One, kAddiX10One, kAddiX10One, kAddiX10One, kAddiX10One,
      kAddiX10One, kAddiX10One, kAddiX10One, kAddiX10One, kJalSelf,
  };
  uint8_t* dram = board.Bus().DramHostPtr(prism::virt_map::kDramBase, sizeof(insns));
  ASSERT_NE(dram, nullptr);
  std::memcpy(dram, insns.data(), sizeof(insns));

  prism::HartContext hart(0U, isa, helpers, board.Bus(), nullptr, /*smp_mode=*/false);
  hart.cpu.pc = prism::virt_map::kDramBase;
  hart.cpu.priv = prism::PrivMode::MACHINE;
  hart.cpu.tlb_ptr = hart.tlb.Data();
  hart.cpu.machine_ptr = &hart.env;
  hart.env.csrs = &hart.csrs;
  hart.env.mmu = &hart.mmu;
  hart.env.tlb = &hart.tlb;
  hart.env.bus = &board.Bus();
  hart.env.stats = &hart.stats;

  prism::ExecutionOptions opts{};
  hart.engine = prism::CreateIrInterpExecutionEngine(opts);

  // 1. Bounded `slice_budget = 2` clamps single-block translation to exact 2 insns.
  auto slice1 = hart.engine->RunSlice(hart, /*slice_budget=*/2ULL, nullptr);
  ASSERT_TRUE(slice1.IsOk()) << slice1.GetStatus().Message();
  EXPECT_EQ(slice1.Value().max_expected_insns, 2U);
  EXPECT_EQ(hart.cpu.instret, 2ULL);
  EXPECT_EQ(hart.cpu.gpr[10], 2ULL);
  EXPECT_EQ(hart.cpu.pc, prism::virt_map::kDramBase + 8ULL);

  // 2. Armed `Sdtrig` `execute=1` trigger on the same 4 KiB page overrides a
  //    larger `slice_budget` down to 1 instruction per slice.
  ASSERT_TRUE(hart.csrs.WriteWithChanges(prism::csr::kTselect, hart.cpu, 0ULL).ok);
  const uint64_t exec_mctrl =
      prism::csr::kMcontrol6Type | prism::csr::kMcontrol6M | prism::csr::kMcontrol6Execute;
  ASSERT_TRUE(hart.csrs.WriteWithChanges(prism::csr::kTdata1, hart.cpu, exec_mctrl).ok);
  ASSERT_TRUE(
      hart.csrs
          .WriteWithChanges(prism::csr::kTdata2, hart.cpu, prism::virt_map::kDramBase + 0x100ULL)
          .ok);
  ASSERT_TRUE(hart.csrs.HasExecTriggerOnPage(hart.cpu.pc, hart.cpu.priv));

  auto slice2 = hart.engine->RunSlice(hart, /*slice_budget=*/4ULL, nullptr);
  ASSERT_TRUE(slice2.IsOk()) << slice2.GetStatus().Message();
  EXPECT_EQ(slice2.Value().max_expected_insns, 1U);
  EXPECT_EQ(hart.cpu.instret, 3ULL);
  EXPECT_EQ(hart.cpu.gpr[10], 3ULL);
  EXPECT_EQ(hart.cpu.pc, prism::virt_map::kDramBase + 12ULL);

  // Disarm the execute trigger and retire the remaining 7 instructions cleanly
  // with `slice_budget = 0` (unlimited, up to `MaxTbInsns()`).
  ASSERT_TRUE(hart.csrs.WriteWithChanges(prism::csr::kTdata1, hart.cpu, 0ULL).ok);
  ASSERT_FALSE(hart.csrs.HasExecTriggerOnPage(hart.cpu.pc, hart.cpu.priv));

  auto slice3 = hart.engine->RunSlice(hart, /*slice_budget=*/0ULL, nullptr);
  ASSERT_TRUE(slice3.IsOk()) << slice3.GetStatus().Message();
  EXPECT_EQ(slice3.Value().max_expected_insns, hart.translator.MaxTbInsns());
  EXPECT_EQ(hart.cpu.instret, 10ULL);
  EXPECT_EQ(hart.cpu.gpr[10], 9ULL);
  EXPECT_EQ(hart.cpu.pc, prism::virt_map::kDramBase + 36ULL);
}

TEST(MachineComponentsTest, VirtBoardMultiSlotVirtioRegistryAndResetDevices) {
  class DummyRngBackend final : public prism::VirtioDeviceBackend {
   public:
    uint32_t DeviceId() const noexcept override { return 4U; }
    uint64_t DeviceFeatures() const noexcept override { return 0ULL; }
    std::span<const prism::VirtqueueConfig> QueueConfigs() const noexcept override {
      return queues_;
    }
    uint64_t ReadConfig(uint64_t, uint8_t) const override { return 0ULL; }
    void OnQueueNotify(uint32_t, prism::VirtioTransportAccess&) override {}
    void OnReset() override { ++reset_count; }

    std::array<prism::VirtqueueConfig, 1> queues_{{prism::VirtqueueConfig{.max_size = 16U}}};
    uint32_t reset_count = 0U;
  };

  prism::VirtBoardConfig cfg{};
  cfg.ram_mb = 4;
  cfg.num_harts = 1U;
  cfg.isa = prism::IsaConfig::Parse("rv64gc_zicntr_sstc").Value();

  auto board_res = prism::VirtBoard::Create(cfg);
  ASSERT_TRUE(board_res.IsOk()) << board_res.GetStatus().Message();
  prism::VirtBoard& board = *board_res.Value();

  // Slot 0 is MMIO-mapped even with no disk attached, reporting DeviceID == 0 and
  // omitted from `ActiveVirtioSlots()`.
  uint64_t dev_id = 99ULL;
  ASSERT_TRUE(board.Bus().ReadPhys(
      prism::virt_map::VirtioSlotBase(0U) + prism::VirtioMmioDevice::kRegDeviceId, 4U, dev_id));
  EXPECT_EQ(dev_id, 0ULL);
  EXPECT_TRUE(board.ActiveVirtioSlots().empty());

  // Attaching an image to Slot 0 and installing a backend in Slot 2 exposes both.
  board.VirtioBlk().AttachMemoryImage(std::vector<uint8_t>(4096U, 0U));
  auto rng = std::make_unique<DummyRngBackend>();
  DummyRngBackend* rng_ptr = rng.get();
  ASSERT_TRUE(board.AttachVirtioDevice(2U, std::move(rng)).IsOk());
  EXPECT_FALSE(board.AttachVirtioDevice(2U, std::make_unique<DummyRngBackend>()).IsOk());
  EXPECT_FALSE(board
                   .AttachVirtioDevice(prism::virt_map::kVirtioSlotCount,
                                       std::make_unique<DummyRngBackend>())
                   .IsOk());

  const auto active = board.ActiveVirtioSlots();
  ASSERT_EQ(active.size(), 2U);
  EXPECT_EQ(active[0].slot, 0U);
  EXPECT_EQ(active[0].base, prism::virt_map::VirtioSlotBase(0U));
  EXPECT_EQ(active[0].irq, prism::virt_map::VirtioSlotIrq(0U));
  EXPECT_EQ(active[1].slot, 2U);
  EXPECT_EQ(active[1].base, prism::virt_map::VirtioSlotBase(2U));
  EXPECT_EQ(active[1].irq, prism::virt_map::VirtioSlotIrq(2U));

  ASSERT_TRUE(board.Bus().ReadPhys(
      prism::virt_map::VirtioSlotBase(2U) + prism::VirtioMmioDevice::kRegDeviceId, 4U, dev_id));
  EXPECT_EQ(dev_id, 4ULL);

  // `ResetDevices()` resets all VirtIO slots, UART, PLIC, and CLINT cleanly.
  board.ClintDev().AdvanceTicks(1234ULL);
  board.Uart().Write(prism::Uart16550::kRegScr, 1U, 0x5AU);
  board.VirtioSlot(2U)->Write(prism::VirtioMmioDevice::kRegStatus, 4U, 3U);

  board.ResetDevices();
  EXPECT_EQ(board.ClintDev().Mtime(), 0ULL);
  EXPECT_EQ(board.Uart().Read(prism::Uart16550::kRegScr, 1U), 0ULL);
  EXPECT_EQ(board.VirtioSlot(2U)->Read(prism::VirtioMmioDevice::kRegStatus, 4U), 0ULL);
  EXPECT_EQ(rng_ptr->reset_count, 1U);
}

TEST(MachineComponentsTest, IoEventLoopPollOnceOneshotAndTimers) {
  auto loop_res = prism::IoEventLoop::Create();
  ASSERT_TRUE(loop_res.IsOk()) << loop_res.GetStatus().Message();
  prism::IoEventLoop& loop = *loop_res.Value();

  int pipe_fds[2] = {-1, -1};
  ASSERT_EQ(::pipe(pipe_fds), 0);
  struct PipeGuard {
    int fds[2];
    ~PipeGuard() {
      for (int fd : fds) {
        if (fd >= 0) {
          ::close(fd);
        }
      }
    }
  } guard{{pipe_fds[0], pipe_fds[1]}};

  EXPECT_FALSE(loop.HasActiveFdWatches());

  // 1. Oneshot watch auto-disarms after firing and can be re-armed via `UpdateFd`.
  int oneshot_hits = 0;
  const prism::WatchId wid = loop.AddFd(
      pipe_fds[0], prism::PollEvents::kRead,
      [&](int fd, prism::PollEvents revents) {
        EXPECT_EQ(fd, pipe_fds[0]);
        EXPECT_TRUE(prism::HasEvent(revents, prism::PollEvents::kRead));
        ++oneshot_hits;
      },
      /*oneshot=*/true);
  ASSERT_NE(wid, prism::kInvalidWatchId);
  EXPECT_TRUE(loop.HasActiveFdWatches());

  const char ch = 'A';
  ASSERT_EQ(::write(pipe_fds[1], &ch, 1), 1);

  EXPECT_EQ(loop.PollOnce(/*timeout_ms=*/50), 1U);
  EXPECT_EQ(oneshot_hits, 1);
  EXPECT_FALSE(loop.HasActiveFdWatches());  // Auto-disarmed.

  // Data is still unread in pipe, so a second `PollOnce` must NOT fire while disarmed.
  EXPECT_EQ(loop.PollOnce(/*timeout_ms=*/5), 0U);
  EXPECT_EQ(oneshot_hits, 1);

  // Re-arming via `UpdateFd` fires again cleanly.
  EXPECT_TRUE(loop.UpdateFd(wid, prism::PollEvents::kRead));
  EXPECT_TRUE(loop.HasActiveFdWatches());
  EXPECT_EQ(loop.PollOnce(/*timeout_ms=*/50), 1U);
  EXPECT_EQ(oneshot_hits, 2);

  char drained = 0;
  ASSERT_EQ(::read(pipe_fds[0], &drained, 1), 1);
  EXPECT_EQ(drained, 'A');
  loop.RemoveFd(wid);

  // 2. One-shot and repeating timers fire deterministically under `PollOnce`.
  int oneshot_timer_hits = 0;
  int repeat_timer_hits = 0;
  const prism::TimerId t1 = loop.AddTimer(std::chrono::milliseconds(5), /*repeating=*/false,
                                          [&]() { ++oneshot_timer_hits; });
  const prism::TimerId t2 = loop.AddTimer(std::chrono::milliseconds(5), /*repeating=*/true,
                                          [&]() { ++repeat_timer_hits; });
  ASSERT_NE(t1, prism::kInvalidTimerId);
  ASSERT_NE(t2, prism::kInvalidTimerId);

  for (int i = 0; i < 6 && repeat_timer_hits < 2; ++i) {
    (void)loop.PollOnce(/*timeout_ms=*/30);
  }
  EXPECT_EQ(oneshot_timer_hits, 1);
  EXPECT_GE(repeat_timer_hits, 2);
  loop.RemoveTimer(t2);
}

TEST(MachineComponentsTest, IoEventLoopThreadSafeReentrantAndCrossThreadRemove) {
  auto loop_res = prism::IoEventLoop::Create();
  ASSERT_TRUE(loop_res.IsOk()) << loop_res.GetStatus().Message();
  prism::IoEventLoop& loop = *loop_res.Value();

  int p1[2] = {-1, -1};
  int p2[2] = {-1, -1};
  ASSERT_EQ(::pipe(p1), 0);
  ASSERT_EQ(::pipe(p2), 0);

  struct PipeGuard {
    int fds[4];
    ~PipeGuard() {
      for (int fd : fds) {
        if (fd >= 0) {
          ::close(fd);
        }
      }
    }
  } guard{{p1[0], p1[1], p2[0], p2[1]}};

  ASSERT_TRUE(loop.Start().IsOk());
  EXPECT_TRUE(loop.IsRunning());

  // 1. Re-entrant `RemoveFd` from inside its own callback must not deadlock.
  std::atomic<bool> reentrant_done{false};
  prism::WatchId self_wid = prism::kInvalidWatchId;
  self_wid = loop.AddFd(p1[0], prism::PollEvents::kRead, [&](int fd, prism::PollEvents) {
    char buf[8];
    const ssize_t n = ::read(fd, buf, sizeof(buf));
    (void)n;
    loop.RemoveFd(self_wid);
    reentrant_done.store(true, std::memory_order_release);
  });

  const char byte = 'X';
  ASSERT_EQ(::write(p1[1], &byte, 1), 1);
  EXPECT_TRUE(
      prism::test::WaitUntil([&]() { return reentrant_done.load(std::memory_order_acquire); }));

  // 2. Cross-thread `RemoveFd` must block until an in-flight callback finishes.
  std::atomic<bool> cb_entered{false};
  std::atomic<bool> cb_finished{false};
  const prism::WatchId barrier_wid =
      loop.AddFd(p2[0], prism::PollEvents::kRead, [&](int fd, prism::PollEvents) {
        char buf[8];
        const ssize_t n = ::read(fd, buf, sizeof(buf));
        (void)n;
        cb_entered.store(true, std::memory_order_release);
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        cb_finished.store(true, std::memory_order_release);
      });

  ASSERT_EQ(::write(p2[1], &byte, 1), 1);
  ASSERT_TRUE(prism::test::WaitUntil([&]() { return cb_entered.load(std::memory_order_acquire); }));

  // `RemoveFd` returns strictly AFTER `cb_finished` becomes true.
  loop.RemoveFd(barrier_wid);
  EXPECT_TRUE(cb_finished.load(std::memory_order_acquire));

  loop.Stop();
  EXPECT_FALSE(loop.IsRunning());
}

TEST(MachineComponentsTest, IoEventLoopPostRunsTasksOnLoopThreadAndWakesPoll) {
  auto loop_res = prism::IoEventLoop::Create();
  ASSERT_TRUE(loop_res.IsOk()) << loop_res.GetStatus().Message();
  prism::IoEventLoop& loop = *loop_res.Value();

  // 1. Synchronous `PollOnce` runs posted tasks immediately without waiting for timeout.
  std::vector<uint32_t> order;
  loop.Post([&]() { order.push_back(1U); });
  loop.Post([&]() { order.push_back(2U); });
  EXPECT_EQ(loop.PollOnce(500), 2U);
  ASSERT_EQ(order.size(), 2U);
  EXPECT_EQ(order[0], 1U);
  EXPECT_EQ(order[1], 2U);

  // 2. Background thread `Post` wakes sleeping `::poll()` immediately and executes on I/O thread.
  ASSERT_TRUE(loop.Start().IsOk());
  std::atomic<bool> done{false};
  std::thread::id caller_tid = std::this_thread::get_id();
  std::thread::id worker_tid{};

  loop.Post([&]() {
    worker_tid = std::this_thread::get_id();
    // Re-entrant `Post` inside a posted task must also run cleanly.
    loop.Post([&]() { done.store(true, std::memory_order_release); });
  });

  EXPECT_TRUE(prism::test::WaitUntil([&]() { return done.load(std::memory_order_acquire); }));
  EXPECT_NE(worker_tid, std::thread::id{});
  EXPECT_NE(worker_tid, caller_tid);

  loop.Stop();
  EXPECT_FALSE(loop.IsRunning());
}

TEST(IoEventLoopTest, RunOnLoopSyncExecutesOnIoThreadAndSupportsReentrancy) {
  auto loop_res = prism::IoEventLoop::Create();
  ASSERT_TRUE(loop_res.IsOk()) << loop_res.GetStatus().Message();
  prism::IoEventLoop& loop = *loop_res.Value();

  const std::thread::id caller_tid = std::this_thread::get_id();

  // 1. When stopped, `RunOnLoopSync` executes inline on the caller thread.
  std::thread::id stopped_tid{};
  loop.RunOnLoopSync([&]() { stopped_tid = std::this_thread::get_id(); });
  EXPECT_EQ(stopped_tid, caller_tid);

  // 2. When running, `RunOnLoopSync` marshals onto the background I/O thread
  //    and supports nested re-entrant `RunOnLoopSync` without deadlocking.
  ASSERT_TRUE(loop.Start().IsOk());

  std::thread::id outer_tid{};
  std::thread::id inner_tid{};
  bool inner_ran = false;
  loop.RunOnLoopSync([&]() {
    outer_tid = std::this_thread::get_id();
    loop.RunOnLoopSync([&]() {
      inner_tid = std::this_thread::get_id();
      inner_ran = true;
    });
  });

  EXPECT_TRUE(inner_ran);
  EXPECT_NE(outer_tid, std::thread::id{});
  EXPECT_NE(outer_tid, caller_tid);
  EXPECT_EQ(inner_tid, outer_tid);

  // 3. After `Stop()`, `RunOnLoopSync` again executes inline on the caller thread.
  loop.Stop();
  std::thread::id post_stop_tid{};
  loop.RunOnLoopSync([&]() { post_stop_tid = std::this_thread::get_id(); });
  EXPECT_EQ(post_stop_tid, caller_tid);
}

TEST(IoEventLoopTest, SignalWatchDeliversAndRemovesCleanly) {
  auto loop_res = prism::IoEventLoop::Create();
  ASSERT_TRUE(loop_res.IsOk()) << loop_res.GetStatus().Message();
  prism::IoEventLoop& loop = *loop_res.Value();

  EXPECT_EQ(loop.AddSignal(0, [](int) {}), prism::kInvalidSignalId);
  EXPECT_EQ(loop.AddSignal(SIGUSR1, nullptr), prism::kInvalidSignalId);
  EXPECT_FALSE(loop.RemoveSignal(prism::kInvalidSignalId));

  ASSERT_TRUE(loop.Start().IsOk());

  std::atomic<int> observed_signum{0};
  std::atomic<int> hits{0};
  const prism::SignalId sig_id = loop.AddSignal(SIGUSR1, [&](int signum) {
    observed_signum.store(signum, std::memory_order_release);
    hits.fetch_add(1, std::memory_order_acq_rel);
  });
  ASSERT_NE(sig_id, prism::kInvalidSignalId);

  ASSERT_EQ(::raise(SIGUSR1), 0);
  EXPECT_TRUE(prism::test::WaitUntil([&]() { return hits.load(std::memory_order_acquire) >= 1; }));
  EXPECT_EQ(observed_signum.load(std::memory_order_acquire), SIGUSR1);

  EXPECT_TRUE(loop.RemoveSignal(sig_id));
  EXPECT_FALSE(loop.RemoveSignal(sig_id));

  loop.Stop();
}

TEST(IoEventLoopTest, ConcurrentStopCallsAreSafe) {
  auto loop_res = prism::IoEventLoop::Create();
  ASSERT_TRUE(loop_res.IsOk()) << loop_res.GetStatus().Message();
  prism::IoEventLoop& loop = *loop_res.Value();

  for (int iter = 0; iter < 5; ++iter) {
    ASSERT_TRUE(loop.Start().IsOk());

    std::atomic<int> ticks{0};
    const prism::TimerId tid =
        loop.AddTimer(std::chrono::milliseconds(5), /*repeating=*/true,
                      [&]() { ticks.fetch_add(1, std::memory_order_relaxed); });
    ASSERT_NE(tid, prism::kInvalidTimerId);

    std::atomic<bool> go{false};
    std::thread t1([&]() {
      while (!go.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      loop.Stop();
    });
    std::thread t2([&]() {
      while (!go.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      loop.Stop();
    });

    go.store(true, std::memory_order_release);
    t1.join();
    t2.join();

    EXPECT_FALSE(loop.IsRunning());
    loop.RemoveTimer(tid);
  }
}

TEST(IoEventLoopTest, PollOnceRespectsDisconnectAndNonZeroTimeout) {
  auto loop_res = prism::IoEventLoop::Create();
  ASSERT_TRUE(loop_res.IsOk()) << loop_res.GetStatus().Message();
  prism::IoEventLoop& loop = *loop_res.Value();

  // 1. Empty loop returns immediately with `0` without sleeping for `timeout_ms`.
  EXPECT_EQ(loop.PollOnce(/*timeout_ms=*/50), 0U);

  int pipe_fds[2] = {-1, -1};
  ASSERT_EQ(::pipe(pipe_fds), 0);
  struct PipeGuard {
    int fds[2];
    ~PipeGuard() {
      for (int fd : fds) {
        if (fd >= 0) {
          ::close(fd);
        }
      }
    }
  } guard{{pipe_fds[0], pipe_fds[1]}};

  // 2. Idle watch with non-zero timeout returns `0` cleanly after timeout without hanging.
  prism::PollEvents observed = prism::PollEvents::kNone;
  bool active_during_oneshot_cb = false;
  const prism::WatchId wid = loop.AddFd(
      pipe_fds[0], prism::PollEvents::kRead,
      [&](int /*fd*/, prism::PollEvents revents) {
        observed = revents;
        active_during_oneshot_cb = loop.HasActiveFdWatches();
      },
      /*oneshot=*/true);
  ASSERT_NE(wid, prism::kInvalidWatchId);
  EXPECT_EQ(loop.PollOnce(/*timeout_ms=*/20), 0U);
  EXPECT_EQ(observed, prism::PollEvents::kNone);

  // 3. Closing the write end delivers `kHangUp` (`UV_DISCONNECT`) and keeps
  //    `HasActiveFdWatches()` true while the oneshot callback is executing.
  ::close(pipe_fds[1]);
  guard.fds[1] = -1;
  EXPECT_EQ(loop.PollOnce(/*timeout_ms=*/50), 1U);
  EXPECT_TRUE(prism::HasEvent(observed, prism::PollEvents::kHangUp));
  EXPECT_TRUE(active_during_oneshot_cb);
  EXPECT_FALSE(loop.HasActiveFdWatches());
  loop.RemoveFd(wid);

  // 4. `PollEvents::kHangUp`-only watch (like `libslirp`'s `ERR|HUP` backpressure
  //    state) maps to non-zero `UV_DISCONNECT`, registers cleanly without
  //    failing or spinning, and transitions to `kRead` (`UV_READABLE | UV_DISCONNECT`)
  //    via `UpdateFd` to deliver `kHangUp` portably on both macOS `kqueue` and
  //    Linux `epoll`.
  prism::PollEvents hup_only_events = prism::PollEvents::kNone;
  const prism::WatchId hup_wid = loop.AddFd(
      pipe_fds[0], prism::PollEvents::kHangUp,
      [&](int /*fd*/, prism::PollEvents revents) { hup_only_events = revents; },
      /*oneshot=*/true);
  ASSERT_NE(hup_wid, prism::kInvalidWatchId);
  EXPECT_TRUE(loop.HasActiveFdWatches());
  EXPECT_TRUE(loop.UpdateFd(hup_wid, prism::PollEvents::kRead));
  EXPECT_EQ(loop.PollOnce(/*timeout_ms=*/50), 1U);
  EXPECT_TRUE(prism::HasEvent(hup_only_events, prism::PollEvents::kHangUp));
  loop.RemoveFd(hup_wid);
  EXPECT_FALSE(loop.HasActiveFdWatches());
}

TEST(IoEventLoopTest, PollOnceDrainsPostFromLastOneshotWatch) {
  auto loop_res = prism::IoEventLoop::Create();
  ASSERT_TRUE(loop_res.IsOk()) << loop_res.GetStatus().Message();
  prism::IoEventLoop& loop = *loop_res.Value();

  int pipe_fds[2] = {-1, -1};
  ASSERT_EQ(::pipe(pipe_fds), 0);
  struct PipeGuard {
    int fds[2];
    ~PipeGuard() {
      for (int fd : fds) {
        if (fd >= 0) {
          ::close(fd);
        }
      }
    }
  } guard{{pipe_fds[0], pipe_fds[1]}};

  // Register a single `oneshot` watch (the only handle on the loop). Once it
  // fires, `uv_loop_alive()` drops to 0, yet a `Post()` queued from inside the
  // callback must still execute during this same `PollOnce()` call.
  bool fd_ran = false;
  bool posted_ran = false;
  const prism::WatchId wid = loop.AddFd(
      pipe_fds[0], prism::PollEvents::kRead,
      [&](int fd, prism::PollEvents) {
        char ch = 0;
        const ssize_t n = ::read(fd, &ch, 1);
        (void)n;
        fd_ran = true;
        loop.Post([&]() { posted_ran = true; });
      },
      /*oneshot=*/true);
  ASSERT_NE(wid, prism::kInvalidWatchId);

  const char byte = 'P';
  ASSERT_EQ(::write(pipe_fds[1], &byte, 1), 1);

  EXPECT_EQ(loop.PollOnce(/*timeout_ms=*/50), 2U);
  EXPECT_TRUE(fd_ran);
  EXPECT_TRUE(posted_ran);
  EXPECT_FALSE(loop.HasActiveFdWatches());
  loop.RemoveFd(wid);
}

TEST(IoEventLoopTest, ConcurrentRunOnLoopSyncWithStopAndReentrantStop) {
  // 1. Concurrent `RunOnLoopSync()` racing with `Stop()` must never strand a
  //    waiter or race under TSan across repeated start/stop cycles.
  {
    auto loop_res = prism::IoEventLoop::Create();
    ASSERT_TRUE(loop_res.IsOk()) << loop_res.GetStatus().Message();
    prism::IoEventLoop& loop = *loop_res.Value();

    for (int iter = 0; iter < 10; ++iter) {
      ASSERT_TRUE(loop.Start().IsOk());

      std::atomic<bool> go{false};
      std::atomic<int> sync_runs{0};
      constexpr int kCalls = 8;

      std::thread sync_thread([&]() {
        while (!go.load(std::memory_order_acquire)) {
          std::this_thread::yield();
        }
        for (int i = 0; i < kCalls; ++i) {
          loop.RunOnLoopSync([&]() { sync_runs.fetch_add(1, std::memory_order_relaxed); });
        }
      });

      std::thread stop_thread([&]() {
        while (!go.load(std::memory_order_acquire)) {
          std::this_thread::yield();
        }
        loop.Stop();
      });

      go.store(true, std::memory_order_release);
      sync_thread.join();
      stop_thread.join();

      EXPECT_EQ(sync_runs.load(std::memory_order_acquire), kCalls);
      EXPECT_FALSE(loop.IsRunning());
    }
  }

  // 2. Re-entrant `Stop()` from inside a posted task (both queued before
  //    `Start()` to leave a residual `loop_.stop_flag`, and queued while
  //    running) must allow subsequent `RunOnLoopSync()` and clean loop
  //    destruction without stranding or failing `uv_loop_close()`.
  for (bool post_before_start : {true, false}) {
    auto loop_res = prism::IoEventLoop::Create();
    ASSERT_TRUE(loop_res.IsOk()) << loop_res.GetStatus().Message();
    std::unique_ptr<prism::IoEventLoop> loop = std::move(loop_res).Value();

    std::atomic<bool> self_stop_ran{false};
    auto enqueue_self_stop = [&]() {
      loop->Post([&]() {
        loop->Stop();
        self_stop_ran.store(true, std::memory_order_release);
      });
    };

    if (post_before_start) {
      enqueue_self_stop();
      ASSERT_TRUE(loop->Start().IsOk());
    } else {
      ASSERT_TRUE(loop->Start().IsOk());
      enqueue_self_stop();
    }

    ASSERT_TRUE(
        prism::test::WaitUntil([&]() { return self_stop_ran.load(std::memory_order_acquire); }));

    // `RunOnLoopSync` waits cleanly for `ThreadMain()` to exit and runs inline.
    bool post_self_stop_ran = false;
    loop->RunOnLoopSync([&]() { post_self_stop_ran = true; });
    EXPECT_TRUE(post_self_stop_ran);

    // Destructor calls `Stop()` and drains all close callbacks cleanly.
    loop.reset();
  }
}

TEST(MachineComponentsTest, VirtBoardMountsVirtioNetInSlot3WhenBackendProvided) {
  class StubNetBackend final : public prism::NetBackend {
   public:
    void SetRxCallback(RxFrameCallback) override {}
    void SendFrame(std::span<const uint8_t>) override {}
    void Reset() override {}
  };

  StubNetBackend stub_net;
  prism::VirtBoardConfig cfg{};
  cfg.ram_mb = 4;
  cfg.num_harts = 1U;
  cfg.isa = prism::IsaConfig::Parse("rv64gc_zicntr_sstc").Value();
  cfg.net_backend = &stub_net;

  auto board_res = prism::VirtBoard::Create(cfg);
  ASSERT_TRUE(board_res.IsOk()) << board_res.GetStatus().Message();
  prism::VirtBoard& board = *board_res.Value();

  ASSERT_NE(board.VirtioNetDev(), nullptr);
  ASSERT_NE(board.VirtioNet(), nullptr);

  uint64_t dev_id = 0ULL;
  ASSERT_TRUE(
      board.Bus().ReadPhys(prism::virt_map::VirtioSlotBase(prism::virt_map::kVirtioNetSlot) +
                               prism::VirtioMmioDevice::kRegDeviceId,
                           4U, dev_id));
  EXPECT_EQ(dev_id, prism::VirtioNetBackend::kDeviceIdNet);

  const auto active = board.ActiveVirtioSlots();
  ASSERT_EQ(active.size(), 1U);
  EXPECT_EQ(active[0].slot, prism::virt_map::kVirtioNetSlot);
  EXPECT_EQ(active[0].base, prism::virt_map::VirtioSlotBase(prism::virt_map::kVirtioNetSlot));
  EXPECT_EQ(active[0].irq, prism::virt_map::VirtioSlotIrq(prism::virt_map::kVirtioNetSlot));
}

TEST(MachineComponentsTest, VirtBoardMountsVirtioFsInSlots4To7) {
  std::string tmpl1 = (std::filesystem::temp_directory_path() / "prism_vb_fs1_XXXXXX").string();
  std::string tmpl2 = (std::filesystem::temp_directory_path() / "prism_vb_fs2_XXXXXX").string();
  ASSERT_NE(::mkdtemp(tmpl1.data()), nullptr);
  ASSERT_NE(::mkdtemp(tmpl2.data()), nullptr);

  struct DirCleanup {
    std::string p1;
    std::string p2;
    ~DirCleanup() {
      std::error_code ec;
      std::filesystem::remove_all(p1, ec);
      std::filesystem::remove_all(p2, ec);
    }
  } cleanup{tmpl1, tmpl2};

  prism::VirtBoardConfig cfg{};
  cfg.ram_mb = 4;
  cfg.num_harts = 1U;
  cfg.isa = prism::IsaConfig::Parse("rv64gc_zicntr_sstc").Value();
  cfg.shares = {
      prism::ShareConfig{tmpl1, "host", false},
      prism::ShareConfig{tmpl2, "rodata", true},
  };

  auto board_res = prism::VirtBoard::Create(cfg);
  ASSERT_TRUE(board_res.IsOk()) << board_res.GetStatus().Message();
  prism::VirtBoard& board = *board_res.Value();

  const auto active = board.ActiveVirtioSlots();
  ASSERT_EQ(active.size(), 2U);
  EXPECT_EQ(active[0].slot, prism::virt_map::kVirtioFsSlotBase);
  EXPECT_EQ(active[1].slot, prism::virt_map::kVirtioFsSlotBase + 1U);

  for (uint32_t i = 0U; i < 2U; ++i) {
    const uint32_t slot = prism::virt_map::kVirtioFsSlotBase + i;
    uint64_t dev_id = 0ULL;
    ASSERT_TRUE(board.Bus().ReadPhys(
        prism::virt_map::VirtioSlotBase(slot) + prism::VirtioMmioDevice::kRegDeviceId, 4U, dev_id));
    EXPECT_EQ(dev_id, prism::VirtioFsBackend::kDeviceIdFs);
  }
}

TEST(MachineComponentsTest, SmpWfiHonorsShortTimerWhenSiblingActive) {
  const prism::IsaConfig isa = prism::IsaConfig::Parse("rv64gc_zicntr_sstc").Value();
  const prism::RuntimeHelperTable helpers = prism::MakeDefaultRuntimeHelpers();

  prism::VirtBoardConfig bcfg{};
  bcfg.ram_mb = 4;
  bcfg.num_harts = 2U;
  bcfg.isa = isa;
  auto board_res = prism::VirtBoard::Create(bcfg);
  ASSERT_TRUE(board_res.IsOk()) << board_res.GetStatus().Message();
  prism::VirtBoard& board = *board_res.Value();
  board.ClintDev().EnableWallClock(prism::virt_map::kTimebaseHz);

  HostConsole console(/*enable_stdin=*/false, /*stdin_fd=*/-1);
  std::vector<std::unique_ptr<prism::HartContext>> harts;
  harts.push_back(std::make_unique<prism::HartContext>(0U, isa, helpers, board.Bus(), nullptr,
                                                       /*smp_mode=*/true));
  harts.push_back(std::make_unique<prism::HartContext>(1U, isa, helpers, board.Bus(), nullptr,
                                                       /*smp_mode=*/true));

  prism::SmpCoordinator smp(board, isa, harts, console, /*logger=*/nullptr);

  // Hart 0 remains active (not parked in WFI), while Hart 1 arms a short 150 us
  // `MTIP` timer (`1500` ticks at 10 MHz) and enters `HandleWfiIdle`.
  harts[1]->env.wfi_requested = true;
  ASSERT_TRUE(
      harts[1]
          ->csrs.DebugWriteWithChanges(prism::csr::kMie, harts[1]->cpu, prism::csr::kIrqMtip)
          .ok);
  const uint64_t now = board.ClintDev().Mtime();
  const uint64_t deadline_ticks = now + 1500ULL;  // 150 us at 10 MHz.
  ASSERT_TRUE(board.Bus().WritePhys(
      prism::virt_map::kClintBase + prism::Clint::kMtimecmpOffset + 8ULL, 8U, deadline_ticks));

  const prism::WfiOutcome out = smp.HandleWfiIdle(*harts[1]);
  EXPECT_TRUE(out.keep_running);
  EXPECT_FALSE(harts[1]->env.wfi_requested);
  EXPECT_GE(board.ClintDev().Mtime(), deadline_ticks);
  EXPECT_TRUE(board.ClintDev().MtipPending(1U));
}

TEST(MachineComponentsTest, SafepointUnlocksActionAndWakesSteppedWfiHart) {
  const prism::IsaConfig isa = prism::IsaConfig::Parse("rv64gc_zicntr_sstc").Value();
  const prism::RuntimeHelperTable helpers = prism::MakeDefaultRuntimeHelpers();

  prism::VirtBoardConfig bcfg{};
  bcfg.ram_mb = 4;
  bcfg.num_harts = 2U;
  bcfg.isa = isa;
  auto board_res = prism::VirtBoard::Create(bcfg);
  ASSERT_TRUE(board_res.IsOk()) << board_res.GetStatus().Message();
  prism::VirtBoard& board = *board_res.Value();

  HostConsole console(/*enable_stdin=*/false, /*stdin_fd=*/-1);
  std::vector<std::unique_ptr<prism::HartContext>> harts;
  harts.push_back(std::make_unique<prism::HartContext>(0U, isa, helpers, board.Bus(), nullptr,
                                                       /*smp_mode=*/true));
  harts.push_back(std::make_unique<prism::HartContext>(1U, isa, helpers, board.Bus(), nullptr,
                                                       /*smp_mode=*/true));

  prism::SmpCoordinator smp(board, isa, harts, console, /*logger=*/nullptr);
  smp.ResetRunState();

  // Park Hart 1 in a `RunHartLoop`-style WFI loop (`HandleWfiIdle` returns on
  // periodic 2 ms slices while a sibling is active, looping until `wfi_requested`
  // is cleared by an IRQ or by GDB stepping / redirecting PC at a safepoint).
  harts[1]->env.wfi_requested = true;
  std::atomic<bool> hart1_entered{false};
  std::atomic<bool> hart1_exited{false};
  std::thread hart1_thread([&]() {
    hart1_entered.store(true, std::memory_order_release);
    while (harts[1]->env.wfi_requested) {
      smp.CheckSafepoint();
      if (!harts[1]->env.wfi_requested) {
        break;
      }
      const prism::WfiOutcome out =
          smp.HandleWfiIdle(*harts[1], /*has_external_wake_sources=*/[]() { return true; });
      EXPECT_TRUE(out.keep_running);
    }
    hart1_exited.store(true, std::memory_order_release);
    smp.MarkHartExited();
  });

  while (!hart1_entered.load(std::memory_order_acquire)) {
    std::this_thread::yield();
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(5));

  // Hart 0 runs a GDB-style safepoint (`wake_wfi_after = true`), mutating Hart 1's
  // `wfi_requested` safely while Hart 1 is parked. Hart 1 must NOT exit early
  // during `action()`, and MUST exit promptly once `RunAtSafepoint` completes.
  bool ran = smp.RunAtSafepoint(
      [&]() {
        EXPECT_FALSE(hart1_exited.load(std::memory_order_acquire));
        harts[1]->env.wfi_requested = false;
        harts[1]->cpu.pc = prism::virt_map::kDramBase + 0x100ULL;
      },
      /*wake_wfi_after=*/true);
  EXPECT_TRUE(ran);

  hart1_thread.join();
  EXPECT_TRUE(hart1_exited.load(std::memory_order_acquire));
  EXPECT_EQ(harts[1]->cpu.pc, prism::virt_map::kDramBase + 0x100ULL);
  smp.MarkHartExited();
}

TEST(VirtBoardAsyncIoTest, SharedPoolAttachedAndDrainsCleanlyOnResetAndShutdown) {
  std::string share_dir =
      (std::filesystem::temp_directory_path() / "prism_vb_async_XXXXXX").string();
  ASSERT_NE(::mkdtemp(share_dir.data()), nullptr);
  const auto disk_path = std::filesystem::temp_directory_path() / "prism_vb_async_disk_test.img";

  struct Cleanup {
    std::string dir;
    std::filesystem::path disk;
    ~Cleanup() {
      std::error_code ec;
      std::filesystem::remove_all(dir, ec);
      std::filesystem::remove(disk, ec);
    }
  } cleanup{share_dir, disk_path};

  {
    std::ofstream out(disk_path, std::ios::binary | std::ios::trunc);
    std::vector<uint8_t> zeros(4096U, 0U);
    out.write(reinterpret_cast<const char*>(zeros.data()),
              static_cast<std::streamsize>(zeros.size()));
  }
  {
    std::ofstream f(std::filesystem::path(share_dir) / "probe.txt", std::ios::binary);
    f << "hello-async-board";
  }

  std::atomic<int> wake_count{0};
  prism::VirtBoardConfig cfg{};
  cfg.ram_mb = 4;
  cfg.num_harts = 1U;
  cfg.isa = prism::IsaConfig::Parse("rv64gc_zicntr_sstc").Value();
  cfg.disk_path = disk_path.string();
  cfg.shares = {prism::ShareConfig{share_dir, "shared", false}};
  cfg.on_irq_wake = [&]() { wake_count.fetch_add(1, std::memory_order_relaxed); };

  auto board_res = prism::VirtBoard::Create(cfg);
  ASSERT_TRUE(board_res.IsOk()) << board_res.GetStatus().Message();
  prism::VirtBoard& board = *board_res.Value();

  EXPECT_FALSE(board.HasInFlightAsyncIo());

  auto setup_queue = [](prism::VirtioMmioDevice& dev, uint32_t qidx, uint32_t qnum,
                        uint64_t desc_pa, uint64_t avail_pa, uint64_t used_pa) {
    dev.Write(prism::VirtioMmioDevice::kRegQueueSel, 4U, qidx);
    dev.Write(prism::VirtioMmioDevice::kRegQueueNum, 4U, qnum);
    dev.Write(prism::VirtioMmioDevice::kRegQueueDescLow, 4U, static_cast<uint32_t>(desc_pa));
    dev.Write(prism::VirtioMmioDevice::kRegQueueDescHigh, 4U, static_cast<uint32_t>(desc_pa >> 32));
    dev.Write(prism::VirtioMmioDevice::kRegQueueDriverLow, 4U, static_cast<uint32_t>(avail_pa));
    dev.Write(prism::VirtioMmioDevice::kRegQueueDriverHigh, 4U,
              static_cast<uint32_t>(avail_pa >> 32));
    dev.Write(prism::VirtioMmioDevice::kRegQueueDeviceLow, 4U, static_cast<uint32_t>(used_pa));
    dev.Write(prism::VirtioMmioDevice::kRegQueueDeviceHigh, 4U,
              static_cast<uint32_t>(used_pa >> 32));
    dev.Write(prism::VirtioMmioDevice::kRegQueueReady, 4U, 1U);
    dev.Write(prism::VirtioMmioDevice::kRegStatus, 4U, prism::VirtioMmioDevice::kStatusDriverOk);
  };

  constexpr uint64_t kDram = prism::virt_map::kDramBase;
  prism::AddressSpace& bus = board.Bus();

  // 1. Submit an async VirtIO-blk write + FLUSH on Slot 0.
  prism::VirtioMmioDevice& blk = board.VirtioBlkDev();
  constexpr uint64_t kBlkDesc = kDram + 0x10000ULL;
  constexpr uint64_t kBlkAvail = kDram + 0x11000ULL;
  constexpr uint64_t kBlkUsed = kDram + 0x12000ULL;
  constexpr uint64_t kBlkReq = kDram + 0x13000ULL;
  constexpr uint64_t kBlkData = kDram + 0x14000ULL;
  constexpr uint64_t kBlkStatus = kDram + 0x15000ULL;
  setup_queue(blk, 0U, 16U, kBlkDesc, kBlkAvail, kBlkUsed);

  struct BlkReq {
    uint32_t type;
    uint32_t reserved;
    uint64_t sector;
  };
  const BlkReq write_req{prism::VirtioBlkBackend::kReqOut, 0U, 2ULL};
  const BlkReq flush_req{prism::VirtioBlkBackend::kReqFlush, 0U, 0ULL};
  std::memcpy(bus.DramHostPtr(kBlkReq, sizeof(write_req)), &write_req, sizeof(write_req));
  std::memcpy(bus.DramHostPtr(kBlkReq + 32ULL, sizeof(flush_req)), &flush_req, sizeof(flush_req));
  std::memset(bus.DramHostPtr(kBlkData, 512U), 0x7E, 512U);
  std::memset(bus.DramHostPtr(kBlkStatus, 16U), 0xFF, 16U);

  const std::array<prism::VirtqDesc, 5> blk_descs = {{
      {kBlkReq, 16U, prism::VirtioMmioDevice::kDescFlagNext, 1U},
      {kBlkData, 512U, prism::VirtioMmioDevice::kDescFlagNext, 2U},
      {kBlkStatus, 1U, prism::VirtioMmioDevice::kDescFlagWrite, 0U},
      {kBlkReq + 32ULL, 16U, prism::VirtioMmioDevice::kDescFlagNext, 4U},
      {kBlkStatus + 8ULL, 1U, prism::VirtioMmioDevice::kDescFlagWrite, 0U},
  }};
  std::memcpy(bus.DramHostPtr(kBlkDesc, sizeof(blk_descs)), blk_descs.data(), sizeof(blk_descs));
  const uint16_t blk_ring[2] = {0U, 3U};
  const uint16_t blk_avail_idx = 2U;
  std::memcpy(bus.DramHostPtr(kBlkAvail + 4ULL, sizeof(blk_ring)), blk_ring, sizeof(blk_ring));
  std::memcpy(bus.DramHostPtr(kBlkAvail + 2ULL, sizeof(blk_avail_idx)), &blk_avail_idx,
              sizeof(blk_avail_idx));

  // 2. Submit an async VirtIO-fs `FUSE_LOOKUP` on Slot 4 simultaneously.
  prism::VirtioMmioDevice* fs_dev = board.VirtioSlot(prism::virt_map::kVirtioFsSlotBase);
  ASSERT_NE(fs_dev, nullptr);
  constexpr uint64_t kFsDesc = kDram + 0x20000ULL;
  constexpr uint64_t kFsAvail = kDram + 0x21000ULL;
  constexpr uint64_t kFsUsed = kDram + 0x22000ULL;
  constexpr uint64_t kFsIn = kDram + 0x23000ULL;
  constexpr uint64_t kFsOut = kDram + 0x24000ULL;
  setup_queue(*fs_dev, prism::VirtioFsBackend::kQueueRequest, 16U, kFsDesc, kFsAvail, kFsUsed);

  const std::string fname = "probe.txt";
  prism::fuse::FuseInHeader hdr{};
  hdr.len = static_cast<uint32_t>(sizeof(hdr) + fname.size() + 1U);
  hdr.opcode = prism::fuse::kOpLookup;
  hdr.unique = 7ULL;
  hdr.nodeid = prism::fuse::kRootNodeId;
  std::memcpy(bus.DramHostPtr(kFsIn, sizeof(hdr)), &hdr, sizeof(hdr));
  std::memcpy(bus.DramHostPtr(kFsIn + sizeof(hdr), fname.size() + 1U), fname.c_str(),
              fname.size() + 1U);

  const std::array<prism::VirtqDesc, 2> fs_descs = {{
      {kFsIn, hdr.len, prism::VirtioMmioDevice::kDescFlagNext, 1U},
      {kFsOut, 256U, prism::VirtioMmioDevice::kDescFlagWrite, 0U},
  }};
  std::memcpy(bus.DramHostPtr(kFsDesc, sizeof(fs_descs)), fs_descs.data(), sizeof(fs_descs));
  const uint16_t fs_head = 0U;
  const uint16_t fs_avail_idx = 1U;
  std::memcpy(bus.DramHostPtr(kFsAvail + 4ULL, 2U), &fs_head, 2U);
  std::memcpy(bus.DramHostPtr(kFsAvail + 2ULL, 2U), &fs_avail_idx, 2U);

  blk.Write(prism::VirtioMmioDevice::kRegQueueNotify, 4U, 0U);
  fs_dev->Write(prism::VirtioMmioDevice::kRegQueueNotify, 4U,
                prism::VirtioFsBackend::kQueueRequest);

  // Non-destructive `DrainAsyncIo()` must wait for both devices cleanly without
  // discarding the disk write or resetting device state.
  board.DrainAsyncIo();

  uint16_t blk_used_idx = 0U;
  uint16_t fs_used_idx = 0U;
  std::memcpy(&blk_used_idx, bus.DramHostPtr(kBlkUsed + 2ULL, 2U), 2U);
  std::memcpy(&fs_used_idx, bus.DramHostPtr(kFsUsed + 2ULL, 2U), 2U);
  EXPECT_EQ(blk_used_idx, 2U);
  EXPECT_EQ(fs_used_idx, 1U);
  EXPECT_EQ(*bus.DramHostPtr(kBlkStatus, 1U), prism::VirtioBlkBackend::kStatusOk);
  EXPECT_EQ(*bus.DramHostPtr(kBlkStatus + 8ULL, 1U), prism::VirtioBlkBackend::kStatusOk);

  prism::fuse::FuseOutHeader out_hdr{};
  std::memcpy(&out_hdr, bus.DramHostPtr(kFsOut, sizeof(out_hdr)), sizeof(out_hdr));
  EXPECT_EQ(out_hdr.error, 0);
  EXPECT_TRUE(
      prism::test::WaitUntil([&]() { return wake_count.load(std::memory_order_acquire) >= 1; }));

  // Verify the written sector persisted cleanly on disk.
  {
    std::ifstream in(disk_path, std::ios::binary);
    in.seekg(2 * 512);
    char b = 0;
    in.read(&b, 1);
    EXPECT_EQ(static_cast<uint8_t>(b), 0x7EU);
  }

  board.ResetDevices();
  EXPECT_EQ(blk.Read(prism::VirtioMmioDevice::kRegStatus, 4U), 0ULL);
  EXPECT_EQ(fs_dev->Read(prism::VirtioMmioDevice::kRegStatus, 4U), 0ULL);

  board.ShutdownAsyncIo();
  board.ShutdownAsyncIo();  // Must be idempotent.
  EXPECT_FALSE(board.HasInFlightAsyncIo());
}

TEST(VirtBoardAsyncIoTest, CrossDeviceBackpressureDoesNotStallSiblingDevice) {
  std::string share_dir =
      (std::filesystem::temp_directory_path() / "prism_vb_cross_bp_XXXXXX").string();
  ASSERT_NE(::mkdtemp(share_dir.data()), nullptr);
  struct DirCleanup {
    std::string dir;
    ~DirCleanup() {
      std::error_code ec;
      std::filesystem::remove_all(dir, ec);
    }
  } cleanup{share_dir};
  {
    std::ofstream f(std::filesystem::path(share_dir) / "item.txt", std::ios::binary);
    f << "cross-device";
  }

  prism::AddressSpace bus(prism::virt_map::kDramBase, 512ULL * 1024ULL);
  prism::Plic plic(1U);

  auto blk_backend = std::make_unique<prism::VirtioBlkBackend>();
  prism::VirtioBlkBackend* blk_raw = blk_backend.get();
  blk_raw->AttachMemoryImage(std::vector<uint8_t>(8U * 512U, 0x4DU));
  prism::VirtioMmioDevice blk_dev(bus, plic, 1U, std::move(blk_backend));

  auto srv_res = prism::FuseServer::Create(prism::ShareConfig{share_dir, "xshare", false});
  ASSERT_TRUE(srv_res.IsOk());
  auto fs_backend = std::make_unique<prism::VirtioFsBackend>(std::move(srv_res).Value());
  prism::VirtioFsBackend* fs_raw = fs_backend.get();
  prism::VirtioMmioDevice fs_dev(bus, plic, 5U, std::move(fs_backend));

  // Share a 1-worker, 1-slot `AsyncIoPool` between BOTH devices: Device A fills
  // the pool while Device B starts with `in_flight == 0` and hits backpressure.
  prism::AsyncIoPool tiny_pool(/*num_workers=*/1U, /*max_queue_depth=*/1U);
  blk_raw->AttachAsyncIo(&tiny_pool, &blk_dev);
  fs_raw->AttachAsyncIo(&tiny_pool, &fs_dev);

  auto setup_queue = [](prism::VirtioMmioDevice& dev, uint32_t qidx, uint32_t qnum,
                        uint64_t desc_pa, uint64_t avail_pa, uint64_t used_pa) {
    dev.Write(prism::VirtioMmioDevice::kRegQueueSel, 4U, qidx);
    dev.Write(prism::VirtioMmioDevice::kRegQueueNum, 4U, qnum);
    dev.Write(prism::VirtioMmioDevice::kRegQueueDescLow, 4U, static_cast<uint32_t>(desc_pa));
    dev.Write(prism::VirtioMmioDevice::kRegQueueDescHigh, 4U, static_cast<uint32_t>(desc_pa >> 32));
    dev.Write(prism::VirtioMmioDevice::kRegQueueDriverLow, 4U, static_cast<uint32_t>(avail_pa));
    dev.Write(prism::VirtioMmioDevice::kRegQueueDriverHigh, 4U,
              static_cast<uint32_t>(avail_pa >> 32));
    dev.Write(prism::VirtioMmioDevice::kRegQueueDeviceLow, 4U, static_cast<uint32_t>(used_pa));
    dev.Write(prism::VirtioMmioDevice::kRegQueueDeviceHigh, 4U,
              static_cast<uint32_t>(used_pa >> 32));
    dev.Write(prism::VirtioMmioDevice::kRegQueueReady, 4U, 1U);
    dev.Write(prism::VirtioMmioDevice::kRegStatus, 4U, prism::VirtioMmioDevice::kStatusDriverOk);
  };

  constexpr uint64_t kDram = prism::virt_map::kDramBase;
  constexpr uint64_t kBlkDesc = kDram + 0x10000ULL;
  constexpr uint64_t kBlkAvail = kDram + 0x11000ULL;
  constexpr uint64_t kBlkUsed = kDram + 0x12000ULL;
  constexpr uint64_t kFsDesc = kDram + 0x20000ULL;
  constexpr uint64_t kFsAvail = kDram + 0x21000ULL;
  constexpr uint64_t kFsUsed = kDram + 0x22000ULL;
  setup_queue(blk_dev, 0U, 16U, kBlkDesc, kBlkAvail, kBlkUsed);
  setup_queue(fs_dev, prism::VirtioFsBackend::kQueueRequest, 16U, kFsDesc, kFsAvail, kFsUsed);

  struct BlkReq {
    uint32_t type;
    uint32_t reserved;
    uint64_t sector;
  };
  constexpr uint16_t kN = 4U;
  for (uint16_t i = 0U; i < kN; ++i) {
    const uint64_t req_pa = kDram + 0x30000ULL + i * 32ULL;
    const uint64_t data_pa = kDram + 0x34000ULL + i * 512ULL;
    const uint64_t st_pa = kDram + 0x38000ULL + i * 16ULL;
    const BlkReq req{prism::VirtioBlkBackend::kReqIn, 0U, static_cast<uint64_t>(i)};
    std::memcpy(bus.DramHostPtr(req_pa, sizeof(req)), &req, sizeof(req));
    const uint16_t d0 = static_cast<uint16_t>(i * 3U);
    const std::array<prism::VirtqDesc, 3> descs = {{
        {req_pa, 16U, prism::VirtioMmioDevice::kDescFlagNext, static_cast<uint16_t>(d0 + 1U)},
        {data_pa, 512U,
         prism::VirtioMmioDevice::kDescFlagNext | prism::VirtioMmioDevice::kDescFlagWrite,
         static_cast<uint16_t>(d0 + 2U)},
        {st_pa, 1U, prism::VirtioMmioDevice::kDescFlagWrite, 0U},
    }};
    std::memcpy(bus.DramHostPtr(kBlkDesc + d0 * sizeof(prism::VirtqDesc), sizeof(descs)),
                descs.data(), sizeof(descs));
    std::memcpy(bus.DramHostPtr(kBlkAvail + 4ULL + i * 2ULL, 2U), &d0, 2U);

    const std::string fname = "item.txt";
    prism::fuse::FuseInHeader hdr{};
    hdr.len = static_cast<uint32_t>(sizeof(hdr) + fname.size() + 1U);
    hdr.opcode = prism::fuse::kOpLookup;
    hdr.unique = 10U + i;
    hdr.nodeid = prism::fuse::kRootNodeId;
    const uint64_t in_pa = kDram + 0x40000ULL + i * 256ULL;
    const uint64_t out_pa = kDram + 0x44000ULL + i * 256ULL;
    std::memcpy(bus.DramHostPtr(in_pa, sizeof(hdr)), &hdr, sizeof(hdr));
    std::memcpy(bus.DramHostPtr(in_pa + sizeof(hdr), fname.size() + 1U), fname.c_str(),
                fname.size() + 1U);
    const uint16_t fd0 = static_cast<uint16_t>(i * 2U);
    const std::array<prism::VirtqDesc, 2> fdescs = {{
        {in_pa, hdr.len, prism::VirtioMmioDevice::kDescFlagNext, static_cast<uint16_t>(fd0 + 1U)},
        {out_pa, 256U, prism::VirtioMmioDevice::kDescFlagWrite, 0U},
    }};
    std::memcpy(bus.DramHostPtr(kFsDesc + fd0 * sizeof(prism::VirtqDesc), sizeof(fdescs)),
                fdescs.data(), sizeof(fdescs));
    std::memcpy(bus.DramHostPtr(kFsAvail + 4ULL + i * 2ULL, 2U), &fd0, 2U);
  }
  std::memcpy(bus.DramHostPtr(kBlkAvail + 2ULL, 2U), &kN, 2U);
  std::memcpy(bus.DramHostPtr(kFsAvail + 2ULL, 2U), &kN, 2U);

  // Blast Device A (blk) then immediately Device B (fs) onto the 1-slot pool.
  blk_dev.Write(prism::VirtioMmioDevice::kRegQueueNotify, 4U, 0U);
  fs_dev.Write(prism::VirtioMmioDevice::kRegQueueNotify, 4U, prism::VirtioFsBackend::kQueueRequest);

  uint16_t blk_used = 0U;
  uint16_t fs_used = 0U;
  ASSERT_TRUE(prism::test::WaitUntil([&]() {
    blk_used = prism::test::AtomicLoadU16Acquire(bus.DramHostPtr(kBlkUsed + 2ULL, 2U));
    fs_used = prism::test::AtomicLoadU16Acquire(bus.DramHostPtr(kFsUsed + 2ULL, 2U));
    return blk_used == kN && fs_used == kN;
  }));

  EXPECT_EQ(blk_used, kN);
  EXPECT_EQ(fs_used, kN);

  blk_raw->AttachAsyncIo(nullptr, nullptr);
  fs_raw->AttachAsyncIo(nullptr, nullptr);
  tiny_pool.Shutdown();
}

}  // namespace
