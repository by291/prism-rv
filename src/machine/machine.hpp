#pragma once

// =============================================================================
// machine/machine.hpp — Full-System Multi-Hart RISC-V Machine Orchestrator
// =============================================================================
//
// Thin top-level orchestrator composing the QEMU `virt`-compatible RV64
// full-system emulator from six focused sub-components under `src/machine/`:
//   - `VirtBoard`:          Physical `AddressSpace`, 5 QEMU `virt` peripherals,
//                           and ELF64 / OpenSBI+Linux boot image loading.
//   - `HostConsole`:        POSIX raw TTY session, `SIGINT`, `Ctrl-A` escapes,
//                           and multiplexed `stdin` polling.
//   - `HartContext`:        Cache-line-isolated per-hart architectural state.
//   - `ExecutionEngine`:    Pluggable per-hart `JIT` or `IR_INTERP` backend.
//   - `SmpCoordinator`:     Dekker cross-hart SMC coherence, unified `WFI`
//                           idle scheduling, and shutdown/error coordination.
//   - `MachineGdbAdapter`:  Single-hart `GdbTarget` bridge and breakpoints.
//
// HEADER HYGIENE: forward-declares all internal subsystems so `main.cpp` and
// top-level callers incur zero transitive dependency on peripheral headers,
// `Arm64Backend`, `Arm64Trampoline`, or `AsmJit`.
// =============================================================================

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "core/isa_config.hpp"
#include "core/runtime_helpers.hpp"
#include "core/stats.hpp"
#include "core/status.hpp"
#include "core/types.hpp"
#include "core/virt_map.hpp"
#include "fs/share_config.hpp"
#include "net/net_config.hpp"

namespace spdlog {
class logger;
}  // namespace spdlog

namespace prism {

class AddressSpace;
struct CpuState;
class CsrBank;
enum class GdbStopReason : uint8_t;
class GdbStub;
struct HartContext;
class HostConsole;
class IoEventLoop;
class MachineGdbAdapter;
class SharedTbStore;
class SmpCoordinator;
class Uart16550;
class UserNetBackend;
class VirtBoard;

// Configuration parameters controlling `Machine` instantiation and execution,
// grouped into four semantic sub-structs (`boot`, `platform`, `debug`,
// `runtime`).
struct MachineConfig {
  enum class ExecMode {
    JIT,
    IR_INTERP,
  };

  enum class ConsoleMode {
    AUTO,    // Mount VirtIO-console; route stdin to UART until guest activates hvc0.
    UART,    // Omit VirtIO-console; keep 100% of stdin/stdout on NS16550A UART.
    VIRTIO,  // Mount VirtIO-console; route all host stdin unconditionally to hvc0.
  };

  enum class NetMode {
    NONE,  // Omit VirtIO-net (zero extra sockets/timers for bare-metal / xv6 / riscv-tests).
    USER,  // Mount VirtIO-net (Slot 3) backed by rootless `libslirp` user-mode NAT & `hostfwd`.
  };

  // Boot images, guest command line, DTB dump path, and backing disk image.
  struct BootConfig {
    std::string bios_path;  // Optional M-mode firmware (`opensbi-...-fw_dynamic.bin` / `fw_jump`).
    std::string kernel_path;  // RV64 ELF64 executable or raw Linux `Image` (with `--bios`).
    std::string initrd_path;  // Optional Linux `initramfs` (`cpio` / `cpio.gz`, requires `--bios`).
    std::string
        cmdline;  // Optional Linux `/chosen/bootargs` (default: `console=ttyS0 earlycon=sbi`).
    std::string dtb_dump_path;  // Optional path to write the generated DTB for inspection.
    std::string disk_path;      // Optional raw disk image backing VirtIO-blk.
  } boot;

  // Virtual hardware topology, ISA profile, execution engine, and host I/O backends.
  struct PlatformConfig {
    std::string isa_str = "rv64gc_zba_zbb_zbc_zbs_zicond_zicboz_zicbom_zicntr_sstc_svnapot_svpbmt";
    size_t ram_mb = 128;
    uint32_t num_harts = 1U;  // Number of guest RISC-V harts (`1..kMaxHarts`, default `1`).
    ExecMode exec_mode = ExecMode::JIT;
    ConsoleMode console_mode = ConsoleMode::AUTO;
    NetMode net_mode = NetMode::NONE;
    std::vector<HostFwdRule> hostfwd_rules;
    std::vector<ShareConfig> shares;  // Up to 4 VirtIO-fs shares (`--share`, Slots 4..7).
    bool enable_virtio_rng = true;
    bool no_reboot = false;  // Treat `SifiveTest` reset (`0x7777`) as clean poweroff (`exit 0`).
  } platform;

  // GDB Remote Serial Protocol (RSP) stub, IR/ASM dumps, stats, and tracing channels.
  struct DebugConfig {
    // Non-empty `gdb_listen` (`<port>` or `<host>:<port>`) enables the all-stop
    // multi-hart GDB stub; `gdb_wait` pauses all harts at the entry PC until a
    // debugger attaches.
    std::string gdb_listen;
    bool gdb_wait = true;
    bool dump_ir = false;
    bool dump_asm = false;
    bool print_stats = false;
    bool enable_inline_stats = false;  // Emit inline SoftTLB/JumpCache hit counters in JIT code.
    std::string trace_channels;
  } debug;

  // Runtime execution controls and embedding/test hooks (defaults match CLI behavior).
  struct RuntimeConfig {
    bool enable_htif = false;
    uint64_t max_insns = 0;
    bool enable_stdin = true;
    uint64_t insns_per_tick = 1;
    size_t shared_code_cache_bytes =
        0;  // 0 selects `SharedTbStore::kDefaultCapacityBytes` (64 MiB).
    std::function<void(uint8_t)> uart_tx_callback;
  } runtime;
};

// Full-system RV64 machine owning 1..kMaxHarts harts, `VirtBoard`, and runtime orchestration.
class Machine {
 public:
  static constexpr uint64_t kDramBase = virt_map::kDramBase;
  static constexpr uint32_t kMaxHarts = virt_map::kMaxHarts;

  // Default shared JIT code cache in SMP mode (`64 MiB`, matching QEMU's
  // `ram_size / 4` sizing for 256 MiB guests while staying inside ARM64 `±128 MiB` `B` range).
  static constexpr size_t kSmpCodeCacheBytes = 64ULL * 1024ULL * 1024ULL;

  static Result<std::unique_ptr<Machine>> Create(const MachineConfig& cfg);
  ~Machine();

  Machine(const Machine&) = delete;
  Machine& operator=(const Machine&) = delete;

  // Executes until `SifiveTest` poweroff, HTIF `tohost`, `--max-insns`,
  // interactive `Ctrl-A x` / `SIGINT`, or an unrecoverable `WFI` halt.
  Result<int> Run();

  const ExecStats& Stats() const noexcept { return stats_; }
  double WallSeconds() const noexcept { return wall_seconds_; }

  // Returns the bound TCP port of the active GDB stub, or `0` if `--gdb` is disabled.
  uint16_t GdbBoundPort() const noexcept;

  // Returns bound host ports for configured `hostfwd` rules (empty when `--net none`).
  std::vector<uint16_t> BoundHostFwdPorts() const;

  uint32_t HartCount() const noexcept { return static_cast<uint32_t>(harts_.size()); }
  Uart16550& Uart() noexcept;
  const CpuState& Cpu(uint32_t hart_id = 0U) const noexcept;
  const CsrBank& Csrs(uint32_t hart_id = 0U) const noexcept;
  const AddressSpace& Bus() const noexcept;
  AddressSpace& Bus() noexcept;

 private:
  Machine(const MachineConfig& cfg, const IsaConfig& isa);

  void ConfigureTracing();
  void SyncGdbWatch(bool arm);
  bool ShouldNotifyGdbExit() const noexcept;
  void ServeGdbSession(uint32_t initial_stop_hart, GdbStopReason initial_reason,
                       Addr initial_watch_addr = 0ULL);
  void EnterGdbStop(uint32_t hart_id, GdbStopReason reason, Addr watch_addr = 0ULL,
                    uint64_t expected_stop_epoch = 0ULL);
  void ClearGdbBreakpointsAtSafepoint();
  Status PerformWarmReboot();
  Status RunHartLoop(HartContext& hart, bool is_primary);
  bool SyncAfterSlice(HartContext& hart, uint64_t max_expected_delta, int& exit_code);
  void AdvanceClintFromRetired(HartContext& hart, uint64_t max_expected_delta);
  bool DeliverPendingIrq(HartContext& hart);
  bool StepOneInstruction(HartContext& hart, int& exit_code, bool& hit_watchpoint);
  void PrintStatsSummary() const;

  MachineConfig cfg_;
  std::shared_ptr<spdlog::logger> logger_;
  IsaConfig isa_;
  RuntimeHelperTable helpers_;
  std::mutex mmio_amo_mutex_;

  // Destruction order is exact reverse of declaration:
  // `gdb_stub_` -> `gdb_adapter_` -> `io_loop_` -> `smp_` -> `harts_` ->
  // `shared_tb_store_` -> `board_` -> `user_net_` -> `console_`.
  std::unique_ptr<HostConsole> console_;
  std::unique_ptr<UserNetBackend> user_net_;
  std::unique_ptr<VirtBoard> board_;
  std::unique_ptr<SharedTbStore> shared_tb_store_;
  std::vector<std::unique_ptr<HartContext>> harts_;
  std::unique_ptr<SmpCoordinator> smp_;
  std::unique_ptr<IoEventLoop> io_loop_;
  std::unique_ptr<MachineGdbAdapter> gdb_adapter_;
  std::unique_ptr<GdbStub> gdb_stub_;

  ExecStats stats_{};
  uint64_t insns_per_tick_ = 1;
  double wall_seconds_ = 0.0;

  std::atomic<bool> gdb_wake_requested_{false};
  std::atomic<bool> gdb_wfi_interrupted_{false};
  std::atomic<uint64_t> gdb_stop_epoch_{0ULL};
  std::atomic<bool> gdb_exit_notified_{false};
  uint64_t gdb_watch_id_ = 0ULL;
  int watched_gdb_fd_ = -1;
  bool trace_tb_ = false;
  bool trace_trap_ = false;
  bool trace_irq_ = false;
};

}  // namespace prism
