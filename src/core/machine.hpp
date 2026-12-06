#pragma once

// =============================================================================
// core/machine.hpp — Full-System Multi-Hart RISC-V Machine & Dispatcher Loop
// =============================================================================
//
// Wires together every `prism-rv` subsystem into the QEMU `virt`-compatible
// RV64 full-system emulator supporting 1..8 SMP harts (`--smp <N>`):
//   - Physical memory map (`AddressSpace`):
//       * DRAM:        `0x8000_0000` (`cfg.ram_mb` MiB, default 128 MiB)
//       * SiFive Test: `0x0010_0000` (4 KiB, poweroff / reset finisher)
//       * CLINT:       `0x0200_0000` (64 KiB, multi-hart `msip` / `mtimecmp`)
//       * PLIC:        `0x0C00_0000` (64 MiB, `2 * N` contexts)
//       * UART0:       `0x1000_0000` (256 B, PLIC IRQ 10)
//       * VirtIO-blk0: `0x1000_1000` (4 KiB, PLIC IRQ 1)
//   - Per-hart independent execution state (`Machine::Hart`):
//       * `alignas(64) CpuState`, `CsrBank`, `SoftTlb`, `Mmu`, `Translator`,
//         `RuntimeEnv`, `ExecStats`, and `JitState` (`Arm64Trampoline`,
//         `CodeCache`, `Arm64Backend`, `TbCache`).
//       * Zero global JIT compilation locks; macOS per-thread `MAP_JIT` W^X
//         runs natively on each hart thread.
//   - Cross-hart coherence:
//       * Atomic per-page hart bitmask in `AddressSpace` + wait-free Dekker
//         remote `SoftTlbEntry::write_tag` shootdown + per-hart SMC queues.
//       * Shared `condition_variable` coordinating multi-hart `WFI`, CLINT IPIs,
//         PLIC IRQs, monotonic `mtime`, and clean shutdown.
// =============================================================================

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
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
  std::string bios_path;    // Optional M-mode firmware (`opensbi-...-fw_dynamic.bin` / `fw_jump`).
  std::string kernel_path;  // RV64 ELF64 executable or raw Linux `Image` (with `--bios`).
  std::string initrd_path;  // Optional Linux `initramfs` (`cpio` / `cpio.gz`, requires `--bios`).
  std::string
      cmdline;  // Optional Linux `/chosen/bootargs` (defaults to `console=ttyS0 earlycon=sbi`).
  std::string dtb_dump_path;  // Optional path to write the generated DTB for inspection.
  std::string disk_path;
  std::string isa_str = "rv64gc_zicntr_sstc";
  size_t ram_mb = 128;
  uint32_t num_harts = 1U;  // Number of guest RISC-V harts (`1..8`, default `1`).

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
  // Currently supported only with `num_harts == 1`.
  std::string gdb_listen;
  bool gdb_wait = true;

  // Optional runtime knobs used by tests and custom embeddings (safe defaults
  // match production CLI behavior).
  bool enable_stdin = true;
  uint64_t insns_per_tick = 1;
  std::function<void(uint8_t)> uart_tx_callback;
};

// Full-system RV64 machine owning 1..8 harts, shared DRAM/MMIO devices, and JIT/IR runtime.
class Machine {
 public:
  static constexpr uint64_t kDramBase = 0x8000'0000ULL;
  // Per-hart JIT code cache in SMP mode (32 MiB accommodates a full Linux
  // kernel + BusyBox working set per hart without code-cache thrashing).
  static constexpr size_t kSmpCodeCacheBytes = 32ULL * 1024ULL * 1024ULL;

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

  uint32_t HartCount() const noexcept { return static_cast<uint32_t>(harts_.size()); }
  Uart16550& Uart() noexcept { return uart_; }
  const CpuState& Cpu(uint32_t hart_id = 0U) const noexcept { return harts_[hart_id]->cpu; }
  const CsrBank& Csrs(uint32_t hart_id = 0U) const noexcept { return harts_[hart_id]->csrs; }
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
                                                    Arm64BackendConfig backend_cfg,
                                                    size_t code_cache_bytes);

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

  // Per-hart isolated execution context; allocated individually and cache-line
  // padded at `CpuState` to prevent cross-core false sharing under SMP.
  struct Hart {
    alignas(64) CpuState cpu{};
    uint32_t hart_id = 0;
    SoftTlb tlb;
    CsrBank csrs;
    ExecStats stats{};
    RuntimeEnv env{};
    Translator translator;
    Mmu mmu;
    std::unique_ptr<JitState> jit;

    // Cross-hart SMC invalidation queue populated by remote writers and drained
    // exclusively on this hart's own thread at slice boundaries and `fence.i`.
    std::mutex smc_mu;
    std::vector<uint64_t> pending_smc_pages;
    std::atomic<bool> has_pending_smc{false};

    uint64_t last_instret = 0;
    uint64_t tick_remainder = 0;

    Hart(uint32_t id, const IsaConfig& isa, const RuntimeHelperTable& helpers, AddressSpace& bus,
         std::function<void(uint64_t)> on_code_page_write, bool smp_mode);
  };

  Machine(const MachineConfig& cfg, const IsaConfig& isa, AddressSpace bus);

  void ConfigureTracing();

  // Cross-hart SMC coherence and per-hart JIT cache management.
  void MarkHartCodePage(Hart& hart, Addr paddr);
  void ShootdownRemoteWriteTags(uint32_t self_hart_id);
  void BroadcastCodePageWrite(uint64_t paddr, int32_t origin_hart_id);
  void DrainPendingSmc(Hart& hart);
  void InvalidateHartCodePage(Hart& hart, uint64_t paddr);
  void FlushAllJit(Hart& hart);
  void FlushVaddrJit(Hart& hart);

  // Per-hart slice execution, timers, interrupts, and WFI coordination.
  void RequestStop(int exit_code);
  void NotifyWakeAll();
  Status RunHartLoop(Hart& hart, bool is_primary, bool tty_active);
  bool SyncAfterSlice(Hart& hart, uint64_t max_expected_delta, int& exit_code);
  void AdvanceClintFromRetired(Hart& hart, uint64_t max_expected_delta);
  void SyncIrqLines(Hart& hart);
  bool DeliverPendingIrq(Hart& hart);
  bool PollStdin(int timeout_ms, bool tty_active);
  bool HandleWfiIdleSingleHart(Hart& hart, bool tty_active);
  bool HandleWfiIdleMultiHart(Hart& hart, bool tty_active);

  void RunIrInterpStep(Hart& hart, uint32_t max_insns_override = 0);
  bool StepOneInstruction(Hart& hart, int& exit_code);
  Status RunJitSlice(Hart& hart, uint64_t slice_budget);
  Result<CompiledTb*> ResolveTb(Hart& hart, Addr pc);
  void RaiseImmediateTrap(Hart& hart, const TrapCause& trap);
  void PrintStatsSummary() const;
  GdbStopReason BreakpointStopReason(Addr pc) const noexcept;
  void InitGdbCsrList();

  class GdbAdapter;
  friend class GdbAdapter;

  MachineConfig cfg_;
  std::shared_ptr<spdlog::logger> logger_;
  IsaConfig isa_;

  AddressSpace bus_;
  RuntimeHelperTable helpers_;
  std::mutex mmio_amo_mutex_;

  Clint clint_;
  Plic plic_;
  SifiveTest sifive_test_;
  Uart16550 uart_;
  VirtioBlk virtio_blk_;

  std::vector<std::unique_ptr<Hart>> harts_;
  ExecStats stats_{};
  std::optional<Addr> tohost_addr_;

  // Single-hart GDB stub state (only populated when `num_harts == 1` and `--gdb` set).
  std::unique_ptr<GdbAdapter> gdb_adapter_;
  std::unique_ptr<GdbStub> gdb_stub_;
  std::vector<GdbCsrEntry> gdb_csr_list_;
  std::unordered_set<Addr> sw_breakpoints_;
  std::unordered_set<Addr> hw_breakpoints_;
  std::unordered_set<Addr> all_breakpoints_;
  bool gdb_hit_bp_ = false;
  bool gdb_wfi_interrupted_ = false;

  // Multi-hart WFI / timer / shutdown coordination.
  std::mutex wake_mu_;
  std::condition_variable wake_cv_;
  uint32_t sleeping_harts_ = 0;
  std::array<uint64_t, Clint::kMaxHarts> hart_next_timer_{};
  std::atomic<bool> stop_requested_{false};
  std::atomic<int> final_exit_code_{0};
  std::atomic<uint64_t> total_guest_insns_{0};

  std::mutex worker_error_mu_;
  std::atomic<bool> has_worker_error_{false};
  Status worker_error_ = Status::Ok();

  uint64_t next_stdin_poll_insns_ = 0;
  uint64_t next_gdb_poll_insns_ = 0;
  uint64_t insns_per_tick_ = 1;
  double wall_seconds_ = 0.0;

  std::atomic<bool> stdin_eof_{false};
  bool ctrl_a_pending_ = false;
  bool trace_tb_ = false;
  bool trace_trap_ = false;
  bool trace_irq_ = false;
};

}  // namespace prism
