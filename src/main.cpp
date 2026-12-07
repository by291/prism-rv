// =============================================================================
// main.cpp — `prism-rv` Full-System RISC-V Emulator CLI Entrypoint
// =============================================================================

#include <cstdint>
#include <cstdio>
#include <string>

#include <fmt/format.h>
#include <CLI/CLI.hpp>

#include "machine/machine.hpp"

int main(int argc, char** argv) {
  CLI::App app{"prism-rv — RISC-V RV64 full-system QEMU-inspired JIT emulator", "prism-rv"};

  prism::MachineConfig cfg;
  std::string exec_mode = "jit";
  std::string console_mode = "auto";

  app.add_option("--bios", cfg.bios_path,
                 "Path to M-mode firmware (OpenSBI fw_dynamic.bin / fw_jump.bin)")
      ->check(CLI::ExistingFile);
  app.add_option("--kernel", cfg.kernel_path,
                 "Path to RV64 ELF64 binary or raw Linux Image (with --bios)")
      ->required()
      ->check(CLI::ExistingFile);
  app.add_option("--initrd", cfg.initrd_path,
                 "Path to Linux initramfs archive (cpio / cpio.gz, requires --bios)")
      ->check(CLI::ExistingFile);
  app.add_option(
      "--cmdline", cfg.cmdline,
      "Kernel command line for DTB /chosen/bootargs (default: console=ttyS0 earlycon=sbi)");
  app.add_option("--dtb-dump", cfg.dtb_dump_path,
                 "Optional output path to dump generated DTB binary for inspection");
  app.add_option("--drive", cfg.disk_path, "Path to VirtIO-blk raw disk image")
      ->check(CLI::ExistingFile);
  app.add_option("--ram-mb", cfg.ram_mb, "Guest DRAM size in MiB (default: 128)")
      ->default_val(128)
      ->check(CLI::PositiveNumber);
  app.add_option("--smp", cfg.num_harts, "Number of RISC-V harts (1..8, default: 1)")
      ->default_val(1U)
      ->check(CLI::Range(1U, prism::Machine::kMaxHarts));
  app.add_option("--isa", cfg.isa_str, "RV64 ISA string")->default_val("rv64gc_zicntr_sstc");
  app.add_option("--exec", exec_mode, "Execution mode: jit or ir-interp")
      ->default_val("jit")
      ->check(CLI::IsMember({"jit", "ir-interp"}));
  app.add_option("--console", console_mode,
                 "Console input routing: auto (UART -> VirtIO-console), uart, or virtio")
      ->default_val("auto")
      ->check(CLI::IsMember({"auto", "uart", "virtio"}));
  app.add_flag("--no-reboot", cfg.no_reboot,
               "Exit cleanly on guest reboot (SiFive Test reset) instead of warm rebooting");
  app.add_flag("--htif", cfg.enable_htif, "Enable HTIF tohost exit handling for riscv-tests");
  app.add_flag("--dump-ir", cfg.dump_ir, "Dump translated flat IR blocks to stderr");
  app.add_flag("--dump-asm", cfg.dump_asm, "Dump compiled ARM64 machine code to stderr");
  app.add_option("--trace", cfg.trace_channels, "Comma-separated trace channels (tb,trap,irq,all)");
  app.add_flag("--stats", cfg.print_stats, "Print execution statistics summary to stderr");
  app.add_flag("--inline-stats", cfg.enable_inline_stats,
               "Emit inline JIT SoftTLB/JumpCache hit counters (implies --stats)");
  app.add_option("--max-insns", cfg.max_insns,
                 "Maximum guest instructions to execute before halting (0 = unlimited)")
      ->default_val(0);

  bool gdb_nowait = false;
  app.add_option("--gdb", cfg.gdb_listen,
                 "Enable GDB remote stub on <port> or <host>:<port> (pauses at entry by default)");
  app.add_flag("--gdb-nowait", gdb_nowait,
               "Start running immediately when --gdb is enabled instead of pausing at entry");

  CLI11_PARSE(app, argc, argv);

  cfg.gdb_wait = !gdb_nowait;

  if (cfg.enable_inline_stats) {
    cfg.print_stats = true;
  }

  cfg.exec_mode = (exec_mode == "ir-interp") ? prism::MachineConfig::ExecMode::IR_INTERP
                                             : prism::MachineConfig::ExecMode::JIT;
  if (console_mode == "uart") {
    cfg.console_mode = prism::MachineConfig::ConsoleMode::UART;
  } else if (console_mode == "virtio") {
    cfg.console_mode = prism::MachineConfig::ConsoleMode::VIRTIO;
  } else {
    cfg.console_mode = prism::MachineConfig::ConsoleMode::AUTO;
  }

  auto machine_res = prism::Machine::Create(cfg);
  if (!machine_res.IsOk()) {
    fmt::print(stderr, "Error: {}\n", machine_res.GetStatus().Message());
    return 1;
  }

  auto rc = machine_res.Value()->Run();
  if (!rc.IsOk()) {
    fmt::print(stderr, "Error: {}\n", rc.GetStatus().Message());
    return 1;
  }
  return rc.Value();
}
