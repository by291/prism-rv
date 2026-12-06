# Tier 1 Track 4 Implementation Plan

> **Execution Mode:** Native inline execution directly on `main`, one atomic commit per task, strict TDD, `.clang-format` + logical blank lines + detailed comments.

## Task 1: Unify QEMU `virt` Platform Map & `IsaConfig::FormatFdtIsa`
- Add `src/devices/virt_map.hpp` (`namespace prism::virt_map`).
- Update `src/devices/{clint,plic,sifive_test,uart16550,virtio_blk}.hpp` and `src/devices/plic.cpp` to derive board constants from `virt_map` and align `Plic` window (`0x0060'0000ULL`) and default `num_sources` (`95U`).
- Unify `IsaConfig` extension metadata in `src/core/isa_config.{hpp,cpp}` and add `FormatFdtIsa`.
- Update `src/loader/fdt_builder.cpp` to consume `virt_map::*` and `IsaConfig::FormatFdtIsa`.
- Add/update tests in `tests/unit/test_devices.cpp` and `tests/unit/test_fdt_boot.cpp`.
- Verify & commit.

## Task 2: Extract `HostConsole`
- Add `src/machine/host_console.{hpp,cpp}` encapsulating POSIX raw `termios`, RAII `Session` + `SIGINT` handling, `Ctrl-A` state machine (`ProcessInputBytes`), `PollWithExtraFd`, and `WriteStdoutByte`.
- Add `tests/unit/test_machine_components.cpp` testing `HostConsole` escape sequences, passthrough, and signal state.
- Wire into `CMakeLists.txt`, verify & commit.

## Task 3: Clean `RuntimeEnv` (Drop `on_flush_all_tbs` & TLS Tunnel) and Extract `VirtBoard`
- Update `src/core/runtime_helpers.{hpp,cpp}`: replace `on_flush_all_tbs` with `const std::atomic<bool>* stop_requested = nullptr;` and check `on_drain_smc` + `stop_requested` after MMIO/slow stores.
- Update `tests/unit/test_translator_tb.cpp`, `tests/unit/test_chaining.cpp`, `tests/diff/test_ir_vs_jit.cpp`.
- Add `src/machine/virt_board.{hpp,cpp}` owning `AddressSpace` + 5 QEMU `virt` peripherals + boot loading + `SyncHartIrqLines`.
- Add `VirtBoard` unit tests to `tests/unit/test_machine_components.cpp`.
- Verify & commit.

## Task 4: Extract `HartContext`, `ExecutionEngine`, `SmpCoordinator`, and `MachineGdbAdapter`
- Add `src/machine/hart_context.hpp`.
- Add `src/machine/execution_engine.{hpp,cpp}` (`ExecutionEngine`, `JitExecutionEngine`, `IrInterpExecutionEngine`), removing the dead `owner_tb->pcrel` branch in `cross_page`.
- Add `src/machine/smp_coordinator.{hpp,cpp}` unifying SMC coherence and single/multi-hart `HandleWfiIdle`.
- Add `src/machine/gdb_adapter.{hpp,cpp}` (`MachineGdbAdapter`).
- Add unit tests for `SmpCoordinator` and `ExecutionEngine` to `tests/unit/test_machine_components.cpp`.
- Verify & commit.

## Task 5: Move `Machine` to `src/machine/`, Decouple `CMakeLists.txt` & `main.cpp`, Refresh Stale Comments
- Create slim `src/machine/machine.{hpp,cpp}` composing all extracted components; delete `src/core/machine.{hpp,cpp}`.
- Update `CMakeLists.txt`, `src/main.cpp`, and the 4 unit test files including `machine.hpp`.
- Refresh stale comments in `src/frontend/rvc_decoder.hpp`, `src/core/runtime_helpers.{hpp,cpp}`, `src/devices/virtio_blk.hpp`, `src/mmu/mmu.hpp`, `src/core/csr.hpp`.
- Verify & commit.

## Task 6: Full Verification & Whole-Branch `pro` Review
- `clang-format --dry-run --Werror`, Release CTest, ASan+UBSan CTest, 430 fast system tests, `test_xv6_smp.py`.
- Dispatch fresh `pro` whole-branch reviewer across Track 4 commits.
- Report results and STOP awaiting user confirmation.
