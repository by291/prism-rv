// =============================================================================
// main.cpp — `prism-rv` Full-System RISC-V Emulator CLI Entrypoint
// =============================================================================

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include <fmt/format.h>
#include <CLI/CLI.hpp>

#include "fs/share_config.hpp"
#include "machine/machine.hpp"
#include "net/net_config.hpp"

int main(int argc, char** argv) {
  CLI::App app{"prism-rv — RISC-V RV64 full-system QEMU-inspired JIT emulator", "prism-rv"};

  prism::MachineConfig cfg;
  std::string exec_mode = "jit";
  std::string console_mode = "auto";
  std::string net_spec = "none";
  std::vector<std::string> hostfwd_specs;
  std::vector<std::string> share_specs;

  app.add_option("--bios", cfg.boot.bios_path,
                 "Path to M-mode firmware (OpenSBI fw_dynamic.bin / fw_jump.bin)")
      ->check(CLI::ExistingFile);
  app.add_option("--kernel", cfg.boot.kernel_path,
                 "Path to RV64 ELF64 binary or raw Linux Image (with --bios)")
      ->required()
      ->check(CLI::ExistingFile);
  app.add_option("--initrd", cfg.boot.initrd_path,
                 "Path to Linux initramfs archive (cpio / cpio.gz, requires --bios)")
      ->check(CLI::ExistingFile);
  app.add_option(
      "--cmdline", cfg.boot.cmdline,
      "Kernel command line for DTB /chosen/bootargs (default: console=ttyS0 earlycon=sbi)");
  app.add_option("--dtb-dump", cfg.boot.dtb_dump_path,
                 "Optional output path to dump generated DTB binary for inspection");
  app.add_option("--drive", cfg.boot.disk_path, "Path to VirtIO-blk raw disk image")
      ->check(CLI::ExistingFile);
  app.add_option("--ram-mb", cfg.platform.ram_mb, "Guest DRAM size in MiB (default: 128)")
      ->default_val(128)
      ->check(CLI::PositiveNumber);
  app.add_option("--smp", cfg.platform.num_harts, "Number of RISC-V harts (1..8, default: 1)")
      ->default_val(1U)
      ->check(CLI::Range(1U, prism::Machine::kMaxHarts));
  app.add_option("--isa", cfg.platform.isa_str, "RV64 ISA string")
      ->default_val("rv64gc_zba_zbb_zbc_zbs_zicond_zicboz_zicbom_zicntr_sstc_svnapot_svpbmt");
  app.add_option("--exec", exec_mode, "Execution mode: jit or ir-interp")
      ->default_val("jit")
      ->check(CLI::IsMember({"jit", "ir-interp"}));
  app.add_option("--console", console_mode,
                 "Console input routing: auto (UART -> VirtIO-console), uart, or virtio")
      ->default_val("auto")
      ->check(CLI::IsMember({"auto", "uart", "virtio"}));
  auto* net_opt = app.add_option(
      "--net", net_spec,
      "Networking mode: none, user, or user,hostfwd=tcp:[bind]:<hport>-[gip]:<gport>");
  net_opt->default_val("none");
  app.add_option("--hostfwd", hostfwd_specs,
                 "Host-to-guest TCP port forward (repeatable): "
                 "tcp:[bind_addr]:<host_port>-[guest_ip]:<guest_port>");
  app.add_option("--share", share_specs,
                 "Host directory to share via VirtIO-fs (repeatable, max 4): "
                 "<host_dir>[:<tag>][:ro|:rw]");
  app.add_flag("--no-reboot", cfg.platform.no_reboot,
               "Exit cleanly on guest reboot (SiFive Test reset) instead of warm rebooting");
  app.add_flag("--htif", cfg.runtime.enable_htif,
               "Enable HTIF tohost exit handling for riscv-tests");
  app.add_flag("--dump-ir", cfg.debug.dump_ir, "Dump translated flat IR blocks to stderr");
  app.add_flag("--dump-asm", cfg.debug.dump_asm,
               "Dump compiled host machine code (ARM64/x86_64) to stderr");
  app.add_option("--trace", cfg.debug.trace_channels,
                 "Comma-separated trace channels (tb,trap,irq,all)");
  app.add_flag("--stats", cfg.debug.print_stats, "Print execution statistics summary to stderr");
  app.add_flag("--inline-stats", cfg.debug.enable_inline_stats,
               "Emit inline JIT SoftTLB/JumpCache hit counters (implies --stats)");
  app.add_option("--max-insns", cfg.runtime.max_insns,
                 "Maximum guest instructions to execute before halting (0 = unlimited)")
      ->default_val(0);

  bool gdb_nowait = false;
  app.add_option("--gdb", cfg.debug.gdb_listen,
                 "Enable GDB remote stub on <port> or <host>:<port> (pauses at entry by default)");
  app.add_flag("--gdb-nowait", gdb_nowait,
               "Start running immediately when --gdb is enabled instead of pausing at entry");

  CLI11_PARSE(app, argc, argv);

  cfg.debug.gdb_wait = !gdb_nowait;

  if (cfg.debug.enable_inline_stats) {
    cfg.debug.print_stats = true;
  }

  cfg.platform.exec_mode = (exec_mode == "ir-interp") ? prism::MachineConfig::ExecMode::IR_INTERP
                                                      : prism::MachineConfig::ExecMode::JIT;
  if (console_mode == "uart") {
    cfg.platform.console_mode = prism::MachineConfig::ConsoleMode::UART;
  } else if (console_mode == "virtio") {
    cfg.platform.console_mode = prism::MachineConfig::ConsoleMode::VIRTIO;
  } else {
    cfg.platform.console_mode = prism::MachineConfig::ConsoleMode::AUTO;
  }

  bool enable_user_net = false;
  if (const prism::Status net_st =
          prism::ParseNetOption(net_spec, enable_user_net, cfg.platform.hostfwd_rules);
      !net_st.IsOk()) {
    fmt::print(stderr, "Error: {}\n", net_st.Message());
    return 1;
  }

  for (const std::string& spec : hostfwd_specs) {
    auto rule_res = prism::ParseHostFwdRule(spec);
    if (!rule_res.IsOk()) {
      fmt::print(stderr, "Error: {}\n", rule_res.GetStatus().Message());
      return 1;
    }
    cfg.platform.hostfwd_rules.push_back(std::move(rule_res).Value());
  }

  if (!hostfwd_specs.empty()) {
    if (net_opt->count() > 0 && !enable_user_net) {
      fmt::print(stderr, "Error: --hostfwd cannot be combined with --net none\n");
      return 1;
    }
    enable_user_net = true;
  }
  cfg.platform.net_mode =
      enable_user_net ? prism::MachineConfig::NetMode::USER : prism::MachineConfig::NetMode::NONE;

  for (const std::string& spec : share_specs) {
    auto share_res = prism::ParseShareOption(spec);
    if (!share_res.IsOk()) {
      fmt::print(stderr, "Error: {}\n", share_res.GetStatus().Message());
      return 1;
    }
    cfg.platform.shares.push_back(std::move(share_res).Value());
  }

  if (!cfg.platform.shares.empty()) {
    if (const prism::Status share_st = prism::ValidateShareConfigs(cfg.platform.shares);
        !share_st.IsOk()) {
      fmt::print(stderr, "Error: {}\n", share_st.Message());
      return 1;
    }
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
