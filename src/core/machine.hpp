#pragma once

// =============================================================================
// core/machine.hpp — Full-System RISC-V Machine & Dispatcher Execution Loop
// =============================================================================
//
// Wires together every `prism-rv` subsystem into the QEMU `virt`-compatible
// RV64 full-system emulator:
//   - Physical memory map (`AddressSpace`):
//       * DRAM:        `0x8000_0000` (`cfg.ram_mb` MiB, default 128 MiB)
//       * CLINT:       `0x0200_0000` (64 KiB)
//       * PLIC:        `0x0C00_0000` (64 MiB)
//       * UART0:       `0x1000_0000` (256 B, PLIC IRQ 10)
//       * VirtIO-blk0: `0x1000_1000` (4 KiB, PLIC IRQ 1)
//   - Two execution engines over identical `Translator` IR:
//       * `ExecMode::Jit`: ARM64 native JIT (`Arm64Backend` + `CodeCache` +
//         `TbCache` direct chaining + inline `JumpCache` + `SoftTlb`).
//       * `ExecMode::IrInterp`: reference flat IR interpreter (`run_ir_block`).
//   - Deterministic CLINT `mtime` progression, `MTIP`/`MSIP`/`MEIP`/`SEIP`/`STIP`
//     arbitration, interactive non-blocking stdin + `WFI` wakeups, `termios`
//     RAII raw-tty guard, SMC / `fence.i` / `sfence.vma` coherence, and HTIF
//     `tohost` exit support for `riscv-tests`.
// =============================================================================

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <spdlog/logger.h>

#include "core/cpu_state.hpp"
#include "core/csr.hpp"
#include "core/isa_config.hpp"
#include "core/runtime_helpers.hpp"
#include "core/stats.hpp"
#include "core/status.hpp"
#include "core/types.hpp"
#include "devices/clint.hpp"
#include "devices/plic.hpp"
#include "devices/sifive_test.hpp"
#include "devices/uart16550.hpp"
#include "devices/virtio_blk.hpp"
#include "frontend/translator.hpp"
#include "jit/arm64/arm64_backend.hpp"
#include "jit/arm64/trampoline.hpp"
#include "jit/code_cache.hpp"
#include "jit/tb_cache.hpp"
#include "mmu/address_space.hpp"
#include "mmu/mmu.hpp"
#include "mmu/soft_tlb.hpp"

namespace prism {

class GdbStub;
class GdbTarget;
struct GdbCsrEntry;
enum class GdbStopReason : uint8_t;

// Configuration parameters controlling `Machine` instantiation and execution.
struct MachineConfig {
  std::string kernel_path;
  std::string disk_path;
  std::string isa_str = "rv64gc_zicntr_sstc";
  size_t ram_mb = 128;

  enum class ExecMode {
    JIT,
    IR_INTERP,
  } exec_mode = ExecMode::JIT;

  bool dump_ir = false;
  bool dump_asm = false;
  bool print_stats = false;
  bool enable_inline_stats = false;  // Emit inline SoftTLB/JumpCache hit counters in JIT code.
  bool enable_htif = false;
  uint64_t max_insns = 0;
  std::string trace_channels;

  // Optional GDB Remote Serial Protocol (RSP) TCP server configuration:
  // non-empty `gdb_listen` (`<port>` or `<host>:<port>`) enables the stub, and
  // `gdb_wait` pauses execution at the entry PC until a debugger attaches.
  std::string gdb_listen;
  bool gdb_wait = true;

  // Optional runtime knobs used by tests and custom embeddings (safe defaults
  // match production CLI behavior).
  bool enable_stdin = true;
  uint64_t insns_per_tick = 1;
  std::function<void(uint8_t)> uart_tx_callback;
};

// Full-system RV64 machine owning CPU, CSRs, Sv39 MMU, devices, and JIT/IR runtime.
class Machine {
 public:
  static constexpr uint64_t kDramBase = 0x8000'0000ULL;

  static Result<std::unique_ptr<Machine>> Create(const MachineConfig& cfg);
  ~Machine();

  Machine(const Machine&) = delete;
  Machine& operator=(const Machine&) = delete;

  // Executes until HTIF `tohost` termination, `--max-insns`, interactive
  // `Ctrl-A x` / `SIGINT`, or an unrecoverable `WFI` halt. Returns process exit code.
  Result<int> Run();

  const ExecStats& Stats() const noexcept { return stats_; }
  double WallSeconds() const noexcept { return wall_seconds_; }

  // Returns the bound TCP port of the active GDB stub, or `0` if `--gdb` is disabled.
  uint16_t GdbBoundPort() const noexcept;

  Uart16550& Uart() noexcept { return uart_; }
  const CpuState& Cpu() const noexcept { return cpu_; }
  const CsrBank& Csrs() const noexcept { return csrs_; }
  const AddressSpace& Bus() const noexcept { return bus_; }
  AddressSpace& Bus() noexcept { return bus_; }

 private:
  struct JitState {
    struct CrossPageHotEntry {
      uintptr_t slot_addr = 0;
      uint64_t flush_gen = 0;
      uint64_t vflush_gen = 0;
      uint32_t hits = 0;
    };
    static constexpr size_t kCrossPageHotSize = 1024;
    static constexpr size_t kCrossPageHotMask = kCrossPageHotSize - 1U;

    static Result<std::unique_ptr<JitState>> Create(const RuntimeHelperTable& helpers,
                                                    ExecStats* stats,
                                                    Arm64BackendConfig backend_cfg);

    Arm64Trampoline trampoline;
    CodeCache code_cache;
    Arm64Backend backend;
    TbCache tb_cache;
    std::unordered_map<void*, std::pair<CompiledTb*, uint8_t>> patch_slot_owners;
    std::array<CrossPageHotEntry, kCrossPageHotSize> cross_page_hot{};

   private:
    JitState(Arm64Trampoline tramp, CodeCache cache, const RuntimeHelperTable& helpers,
             ExecStats* stats, Arm64BackendConfig backend_cfg);
  };

  Machine(const MachineConfig& cfg, const IsaConfig& isa, AddressSpace bus);

  void ConfigureTracing();
  void InvalidateCodePage(uint64_t paddr);
  void FlushAllJit();
  void FlushVaddrJit();

  bool SyncAfterSlice(uint64_t max_expected_delta, int& exit_code);
  void AdvanceClintFromRetired(uint64_t max_expected_delta);
  void SyncIrqLines();
  bool DeliverPendingIrq();
  bool PollStdin(int timeout_ms, bool tty_active);
  bool HandleWfiIdle(bool tty_active);

  void RunIrInterpStep(uint32_t max_insns_override = 0);
  bool StepOneInstruction(int& exit_code);
  Status RunJitSlice(uint64_t slice_budget);
  Result<CompiledTb*> ResolveTb(Addr pc);
  void RaiseImmediateTrap(const TrapCause& trap);
  void PrintStatsSummary() const;
  GdbStopReason BreakpointStopReason(Addr pc) const noexcept;
  void InitGdbCsrList();

  class GdbAdapter;
  friend class GdbAdapter;

  MachineConfig cfg_;
  std::shared_ptr<spdlog::logger> logger_;
  IsaConfig isa_;

  AddressSpace bus_;
  SoftTlb tlb_;
  CsrBank csrs_;
  ExecStats stats_{};
  RuntimeEnv env_{};
  CpuState cpu_{};
  RuntimeHelperTable helpers_;
  Translator translator_;

  Clint clint_{};
  Plic plic_{};
  SifiveTest sifive_test_;
  Uart16550 uart_;
  VirtioBlk virtio_blk_;
  Mmu mmu_;

  std::unique_ptr<JitState> jit_;
  std::optional<Addr> tohost_addr_;

  std::unique_ptr<GdbAdapter> gdb_adapter_;
  std::unique_ptr<GdbStub> gdb_stub_;
  std::vector<GdbCsrEntry> gdb_csr_list_;
  std::unordered_set<Addr> sw_breakpoints_;
  std::unordered_set<Addr> hw_breakpoints_;
  std::unordered_set<Addr> all_breakpoints_;
  bool gdb_hit_bp_ = false;
  bool gdb_wfi_interrupted_ = false;

  uint64_t last_instret_ = 0;
  uint64_t next_stdin_poll_insns_ = 0;
  uint64_t next_gdb_poll_insns_ = 0;
  uint64_t tick_remainder_ = 0;
  uint64_t insns_per_tick_ = 1;
  double wall_seconds_ = 0.0;

  bool poweroff_requested_ = false;  // Set by `SifiveTest` MMIO poweroff write.
  int poweroff_exit_code_ = 0;       // Exit status decoded from `SifiveTest` command.
  bool stdin_eof_ = false;
  bool ctrl_a_pending_ = false;
  bool trace_tb_ = false;
  bool trace_trap_ = false;
  bool trace_irq_ = false;
};

}  // namespace prism
