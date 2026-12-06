# Tier 1 Track 4: Decompose `Machine` God-Object & Unify QEMU `virt` Platform Map

> **Branch:** `main` (direct incremental commits)
> **Scope:** Track 4 of `architecture_debt_and_extensibility_review.md` (P0 #1, P1 #8, P2 legacy glue/stale comments)
> **Style:** `.clang-format` clean, logical blank lines separating conceptual blocks, detailed explanatory comments, zero C++ exceptions in `src/`, zero warnings under `-Wall -Wextra -Wpedantic`.

---

## 1. Goals & Architectural Invariants

1. **Single source of truth for QEMU `virt` platform topology (`src/devices/virt_map.hpp`)**
   - Centralize all QEMU `virt` addresses, sizes, IRQ numbers, clock frequencies, max harts, and SiFive finisher codes in `namespace prism::virt_map`.
   - Eliminate the PLIC drift between `Plic` (`64 MiB` / `1024` IRQs) and `FdtBuilder` (`6 MiB` / `95` IRQs): both use `virt_map::kPlicSize` (`0x0060'0000ULL`) and `virt_map::kPlicNumSources` (`95U`, while `Plic` still accepts an explicit `num_sources` up to `kMaxIrqs - 1` for unit testing).
   - Keep `Device::kBaseAddr` / `kSize` / `kDefaultIrq` / `kMaxHarts` as `constexpr` aliases of `virt_map::*` so existing unit tests remain source-compatible without duplicating literals.
   - Move FDT ISA property generation (`riscv,isa` + `riscv,isa-extensions`) onto `IsaConfig::FormatFdtIsa` backed by a unified extension metadata table in `src/core/isa_config.cpp`.

2. **Clean layering under `src/machine/`**
   - Move `machine.{hpp,cpp}` out of `src/core/` into `src/machine/`.
   - Decompose `Machine` (~1,900 LOC) into 6 focused, cohesive components:
     - `HostConsole` (`src/machine/host_console.{hpp,cpp}`): POSIX raw `termios`, `SIGINT` RAII session, `Ctrl-A` escape state machine, `stdin` EOF & multiplexed `poll()` (`PollWithExtraFd`), `stdout` writer.
     - `VirtBoard` (`src/machine/virt_board.{hpp,cpp}`): owns `AddressSpace` and the 5 QEMU `virt` devices (`Clint`, `Plic`, `SifiveTest`, `Uart16550`, `VirtioBlk`), registers MMIO apertures from `virt_map`, loads bare-metal ELF or OpenSBI+Linux firmware/kernel/initrd/DTB, configures CLINT wall-clock at `virt_map::kTimebaseHz`, and routes hart IRQ lines.
     - `HartContext` (`src/machine/hart_context.hpp`): per-hart isolated execution context (`alignas(64) CpuState`, `SoftTlb`, `CsrBank`, `Translator`, `Mmu`, `RuntimeEnv`, `ExecStats`, `ExecutionEngine`, per-hart SMC queue).
     - `ExecutionEngine` (`src/machine/execution_engine.{hpp,cpp}`): abstract interface with `JitExecutionEngine` (owns `Arm64Trampoline`, `CodeCache`, `Arm64Backend`, `TbCache`, `edge_hot`; removes dead `owner_tb->pcrel` branch) and `IrInterpExecutionEngine`. Completely hides ARM64/AsmJit headers from `machine.hpp` and `main.cpp`.
     - `SmpCoordinator` (`src/machine/smp_coordinator.{hpp,cpp}`): cross-hart SMC Dekker shootdown & pending queue draining, unified `HandleWfiIdle` (merging `HandleWfiIdleSingleHart` and `HandleWfiIdleMultiHart`), and stop/worker-error/total-insns coordination.
     - `MachineGdbAdapter` (`src/machine/gdb_adapter.{hpp,cpp}`): extracted `GdbTarget` implementation + breakpoint set management.
   - `Machine` (`src/machine/machine.{hpp,cpp}`) becomes a thin orchestrator; `machine.hpp` forward-declares subsystems and drops transitive `#include`s of all 5 devices, `Arm64Backend`, `Arm64Trampoline`, and `AsmJit`.
   - `CMakeLists.txt` tightens `prism_machine` link visibility (`PUBLIC prism_core`, `PRIVATE` for internal subsystems) and `src/main.cpp` uses `prism::Machine::kMaxHarts` instead of `prism::Clint::kMaxHarts`.

3. **Remove legacy glue, TLS tunnels, dead code, and stale comments**
   - Remove `g_tls_hart_id`, `g_tls_cpu`, and `CurrentHartGuard`:
     - Add `const std::atomic<bool>* stop_requested = nullptr;` to `RuntimeEnv`.
     - In `HelperStoreSlow` (and MMIO paths of `HelperSc`/`HelperAmo`), drain `on_drain_smc` (handling synchronous VirtIO DMA self-SMC on the initiating hart's thread) and zero `cpu->exec_budget` when `stop_requested` is set (handling `SifiveTest` immediate exit).
   - Remove unwired `RuntimeEnv::on_flush_all_tbs` (`HelperFenceI` uses `on_drain_smc` + `exec_budget = 0`).
   - Refresh stale comments in `rvc_decoder.hpp`, `runtime_helpers.{hpp,cpp}`, `virtio_blk.hpp`, `mmu.hpp`, and `csr.hpp`.

---

## 2. Verification Criteria

- `clang-format --dry-run --Werror` clean across all added and modified files.
- Release (`build/`) and ASan+UBSan (`build-asan/`) builds: 0 warnings, 100% unit tests pass (including new unit tests for `virt_map`/PLIC/FDT parity, `HostConsole`, `VirtBoard`, `SmpCoordinator`, and `ExecutionEngine`).
- Fast system suite (`test_riscv_tests.py`, `test_gdb_stub.py`, `test_linux_boot.py`): 430/430 pass.
- Full SMP xv6 check (`test_xv6_smp.py`): 1/1 pass.
- Fresh `pro` whole-branch code review returns `APPROVED`.
