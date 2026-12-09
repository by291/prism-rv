cmake_minimum_required(VERSION 3.24)

project(prism-rv VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Locate all third-party dependencies provisioned by vcpkg manifest mode.
find_package(asmjit CONFIG REQUIRED)
find_package(berkeley-softfloat-riscv CONFIG REQUIRED)
find_package(capstone CONFIG REQUIRED)
find_package(CLI11 CONFIG REQUIRED)
find_package(elfio CONFIG REQUIRED)
find_package(fmt CONFIG REQUIRED)
find_package(GTest CONFIG REQUIRED)
find_package(libuv CONFIG REQUIRED)
find_package(PkgConfig REQUIRED)
find_package(Python3 COMPONENTS Interpreter REQUIRED)
find_package(spdlog CONFIG REQUIRED)
find_package(Threads REQUIRED)
find_package(unordered_dense CONFIG REQUIRED)

# Meson-based vcpkg ports (`libslirp` and `dtc`/`libfdt`) expose pkg-config metadata.
pkg_check_modules(SLIRP REQUIRED IMPORTED_TARGET slirp)
pkg_check_modules(FDT QUIET IMPORTED_TARGET libfdt)

# Normalize static vs. shared `libuv` target names behind a single internal alias.
add_library(prism_libuv INTERFACE)
if(TARGET libuv::uv_a)
  target_link_libraries(prism_libuv INTERFACE libuv::uv_a)
elseif(TARGET libuv::uv)
  target_link_libraries(prism_libuv INTERFACE libuv::uv)
else()
  message(FATAL_ERROR "Expected libuv target 'libuv::uv_a' or 'libuv::uv' was not defined.")
endif()

# Expose `libfdt` uniformly whether resolved through pkg-config or raw header/lib lookup.
add_library(prism_libfdt INTERFACE)
if(TARGET PkgConfig::FDT)
  target_link_libraries(prism_libfdt INTERFACE PkgConfig::FDT)
else()
  find_path(PRISM_FDT_INCLUDE_DIR libfdt.h REQUIRED)
  find_library(PRISM_FDT_LIBRARY NAMES fdt REQUIRED)
  target_include_directories(prism_libfdt SYSTEM INTERFACE "${PRISM_FDT_INCLUDE_DIR}")
  target_link_libraries(prism_libfdt INTERFACE "${PRISM_FDT_LIBRARY}")
endif()

# Verify every imported vcpkg and wrapper target name at configure time so downstream
# subsystems can link them directly without target-name mismatches.
foreach(_prism_dep IN ITEMS
    asmjit::asmjit
    berkeley-softfloat-riscv::softfloat
    capstone::capstone
    CLI11::CLI11
    elfio::elfio
    fmt::fmt
    GTest::gtest
    GTest::gtest_main
    PkgConfig::SLIRP
    prism_libfdt
    prism_libuv
    spdlog::spdlog
    unordered_dense::unordered_dense)
  if(NOT TARGET "${_prism_dep}")
    message(FATAL_ERROR "Expected vcpkg target '${_prism_dep}' was not defined.")
  endif()
endforeach()

# Opt-in strict mode used by CI to prevent new compiler warnings from entering `main`.
option(PRISM_WARNINGS_AS_ERRORS "Treat first-party compiler warnings as errors" OFF)

# Shared warning flags applied strictly to prism-rv first-party targets.
add_library(prism_warnings INTERFACE)
target_compile_options(prism_warnings INTERFACE
  -Wall
  -Wextra
  -Wpedantic
)
if(PRISM_WARNINGS_AS_ERRORS)
  target_compile_options(prism_warnings INTERFACE -Werror)
endif()

# Core architectural state, ISA configuration, CSR, trap, and machine runtime.
add_library(prism_core STATIC
  src/core/csr.cpp
  src/core/host_entropy.cpp
  src/core/isa_config.cpp
  src/core/pmp_unit.cpp
  src/core/trap.cpp
  src/core/trigger_unit.cpp
)
target_include_directories(prism_core PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(prism_core
  PUBLIC
    fmt::fmt
    Threads::Threads
  PRIVATE
    prism_warnings
)

# Platform-independent flat IR, verifier, printer, optimizer, and interpreter.
add_library(prism_ir STATIC
  src/ir/ir_builder.cpp
  src/ir/ir_interpreter.cpp
  src/ir/ir_optimizer.cpp
  src/ir/ir_printer.cpp
  src/ir/ir_verifier.cpp
)
target_link_libraries(prism_ir
  PUBLIC
    prism_core
  PRIVATE
    prism_warnings
)

# Physical address space, SoftTLB, and RISC-V Sv39/Sv48/Sv57 MMU.
add_library(prism_mmu STATIC
  src/mmu/address_space.cpp
  src/mmu/guest_memory_inspector.cpp
  src/mmu/mmu.cpp
  src/mmu/page_table_walker.cpp
  src/mmu/soft_tlb.cpp
)
target_link_libraries(prism_mmu
  PUBLIC
    prism_core
  PRIVATE
    prism_warnings
)
# Paged PTE reads and atomic A/D CAS updates use `std::atomic_ref<uint64_t>` over
# `uint8_t`-backed guest DRAM.
target_compile_options(prism_mmu PRIVATE -fno-strict-aliasing)

# Sandboxed cross-platform FUSE v7.31 server and VirtIO-fs share configuration.
add_library(prism_fs STATIC
  src/fs/fuse_codec.cpp
  src/fs/fuse_handle_table.cpp
  src/fs/fuse_server.cpp
  src/fs/sandbox_inode_table.cpp
  src/fs/share_config.cpp
)
target_link_libraries(prism_fs
  PUBLIC
    prism_core
    unordered_dense::unordered_dense
  PRIVATE
    prism_warnings
)

# QEMU `virt` memory-mapped I/O peripherals (SiFive Test, CLINT, PLIC, UART, VirtIO-MMIO).
add_library(prism_devices STATIC
  src/devices/async_io_pool.cpp
  src/devices/clint.cpp
  src/devices/goldfish_rtc.cpp
  src/devices/plic.cpp
  src/devices/sifive_test.cpp
  src/devices/uart16550.cpp
  src/devices/virtio_async_dispatcher.cpp
  src/devices/virtio_blk.cpp
  src/devices/virtio_console.cpp
  src/devices/virtio_fs.cpp
  src/devices/virtio_mmio.cpp
  src/devices/virtio_net.cpp
  src/devices/virtio_rng.cpp
)
target_link_libraries(prism_devices
  PUBLIC
    prism_core
    prism_fs
    prism_mmu
  PRIVATE
    prism_warnings
)
# VirtIO ring indices use `std::atomic_ref<uint16_t>` over `uint8_t`-backed DRAM.
target_compile_options(prism_devices PRIVATE -fno-strict-aliasing)

# Build-time RV64 ISA code generation from `src/frontend/rv64_isa.def`.
set(PRISM_ISA_DEF ${CMAKE_CURRENT_SOURCE_DIR}/src/frontend/rv64_isa.def)
set(PRISM_GEN_DECODER ${CMAKE_CURRENT_SOURCE_DIR}/scripts/gen_decoder.py)
set(PRISM_GENERATED_DIR ${CMAKE_CURRENT_BINARY_DIR}/generated)
set(PRISM_GEN_OPCODES_HPP ${PRISM_GENERATED_DIR}/frontend/rv64_opcodes_gen.hpp)
set(PRISM_GEN_DECODE_TABLE_HPP ${PRISM_GENERATED_DIR}/frontend/rv64_decode_table_gen.hpp)
set(PRISM_GEN_ASM_HPP ${PRISM_GENERATED_DIR}/tests/rv64_asm_gen.hpp)

add_custom_command(
  OUTPUT
    ${PRISM_GEN_OPCODES_HPP}
    ${PRISM_GEN_DECODE_TABLE_HPP}
    ${PRISM_GEN_ASM_HPP}
  COMMAND ${Python3_EXECUTABLE} ${PRISM_GEN_DECODER}
    --input ${PRISM_ISA_DEF}
    --out-opcodes ${PRISM_GEN_OPCODES_HPP}
    --out-table ${PRISM_GEN_DECODE_TABLE_HPP}
    --out-asm ${PRISM_GEN_ASM_HPP}
  DEPENDS
    ${PRISM_ISA_DEF}
    ${PRISM_GEN_DECODER}
  COMMENT "Generating RV64 ISA opcode, decode table, and test assembler headers"
  VERBATIM
)

add_custom_target(prism_generate_isa
  DEPENDS
    ${PRISM_GEN_OPCODES_HPP}
    ${PRISM_GEN_DECODE_TABLE_HPP}
    ${PRISM_GEN_ASM_HPP}
)

# Header-only INTERFACE target propagating both the generated include root and
# build-order dependency to `prism_frontend` and test binaries without linking
# `prism_frontend` into unrelated test layers (e.g., `prism_machine_gdb_tests`).
add_library(prism_isa_codegen INTERFACE)
add_dependencies(prism_isa_codegen prism_generate_isa)
target_include_directories(prism_isa_codegen INTERFACE ${PRISM_GENERATED_DIR})

# Modular RISC-V frontend (RVC expander, declarative 32-bit decode tables,
# per-extension IR translators, and TB translation driver).
add_library(prism_frontend STATIC
  src/frontend/decode_table.cpp
  src/frontend/rvc_decoder.cpp
  src/frontend/trans_priv.cpp
  src/frontend/trans_rva.cpp
  src/frontend/trans_rvb.cpp
  src/frontend/trans_rvd.cpp
  src/frontend/trans_rvf.cpp
  src/frontend/trans_rvi.cpp
  src/frontend/trans_rvm.cpp
  src/frontend/trans_zicsr.cpp
  src/frontend/translator.cpp
)
target_link_libraries(prism_frontend
  PUBLIC
    prism_core
    prism_ir
    prism_isa_codegen
    prism_mmu
  PRIVATE
    prism_warnings
)

# C-ABI runtime helpers bridging core state, MMU, SoftTLB, SoftFloat-3, and stats.
add_library(prism_runtime STATIC
  src/runtime/fp_helpers.cpp
  src/runtime/runtime_helpers.cpp
)
target_link_libraries(prism_runtime
  PUBLIC
    prism_core
  PRIVATE
    berkeley-softfloat-riscv::softfloat
    prism_mmu
    prism_warnings
)
# RV64A AMO and LR/SC helpers use `std::atomic_ref<uint32_t/uint64_t>` over
# `uint8_t`-backed guest DRAM.
target_compile_options(prism_runtime PRIVATE -fno-strict-aliasing)

# Select OS-specific W^X JIT memory implementation and host-architecture backend.
set(PRISM_JIT_EXTRA_LIBS)
if(APPLE)
  set(PRISM_JIT_MEMORY_SRC src/jit/jit_memory_macos.cpp)
elseif(UNIX)
  set(PRISM_JIT_MEMORY_SRC src/jit/jit_memory_linux.cpp)
  include(CheckSymbolExists)
  check_symbol_exists(shm_open "sys/mman.h" PRISM_SHM_OPEN_IN_LIBC)
  if(NOT PRISM_SHM_OPEN_IN_LIBC)
    list(APPEND PRISM_JIT_EXTRA_LIBS rt)
  endif()
else()
  message(FATAL_ERROR "Unsupported host OS for prism_jit JitMemory implementation.")
endif()

string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" _prism_host_arch)
if(_prism_host_arch MATCHES "^(arm64|aarch64)$")
  set(PRISM_HOST_ARCH_DEFINE PRISM_HOST_ARM64=1)
  set(PRISM_JIT_BACKEND_SRCS
    src/jit/arm64/arm64_backend.cpp
    src/jit/arm64/arm64_folding.cpp
    src/jit/arm64/arm64_lower.cpp
    src/jit/arm64/arm64_stubs.cpp
    src/jit/arm64/trampoline.cpp
  )
elseif(_prism_host_arch MATCHES "^(x86_64|amd64)$")
  set(PRISM_HOST_ARCH_DEFINE PRISM_HOST_X86_64=1)
  set(PRISM_JIT_BACKEND_SRCS
    src/jit/x86_64/trampoline.cpp
    src/jit/x86_64/x86_64_backend.cpp
    src/jit/x86_64/x86_64_folding.cpp
    src/jit/x86_64/x86_64_lower.cpp
    src/jit/x86_64/x86_64_stubs.cpp
  )
else()
  message(FATAL_ERROR "Unsupported host architecture '${CMAKE_SYSTEM_PROCESSOR}' for prism_jit.")
endif()

# Target-agnostic linear-scan register allocator and JIT compilation backend.
add_library(prism_jit STATIC
  src/jit/code_cache.cpp
  src/jit/folding.cpp
  src/jit/jit_backend.cpp
  src/jit/jit_target.cpp
  src/jit/jit_trampoline.cpp
  ${PRISM_JIT_MEMORY_SRC}
  src/jit/phys_tb_index.cpp
  src/jit/reg_alloc.cpp
  src/jit/shared_tb_store.cpp
  src/jit/tb_cache.cpp
  src/jit/trampoline_common.cpp
  ${PRISM_JIT_BACKEND_SRCS}
)
target_compile_definitions(prism_jit PUBLIC ${PRISM_HOST_ARCH_DEFINE})
target_link_libraries(prism_jit
  PUBLIC
    prism_core
    prism_ir
    unordered_dense::unordered_dense
  PRIVATE
    asmjit::asmjit
    prism_mmu
    prism_warnings
    ${PRISM_JIT_EXTRA_LIBS}
)
# Atomic 32-bit direct-jump patching (`CodeCache::PatchU32Atomic`) uses
# `std::atomic_ref<uint32_t>` over `uint8_t`-backed executable JIT memory.
target_compile_options(prism_jit PRIVATE -fno-strict-aliasing)

# Capstone-backed RV64 & host (ARM64/x86_64) disassembler and GDB Remote Serial Protocol stub.
add_library(prism_debug STATIC
  src/debug/disassembler.cpp
  src/debug/gdb_rsp.cpp
  src/debug/gdb_stub.cpp
  src/debug/gdb_target_xml.cpp
)
target_link_libraries(prism_debug
  PUBLIC
    prism_core
  PRIVATE
    capstone::capstone
    prism_warnings
    spdlog::spdlog
)

# RV64 ELF64 / raw firmware binary loader and `libfdt`-backed FDT v17 builder.
add_library(prism_loader STATIC
  src/loader/boot_loader.cpp
  src/loader/elf_loader.cpp
  src/loader/fdt_builder.cpp
)
target_link_libraries(prism_loader
  PUBLIC
    prism_core
    prism_mmu
  PRIVATE
    elfio::elfio
    prism_libfdt
    prism_warnings
)

# Cross-platform `libuv`-backed host async I/O event loop shared by `prism_machine` and `prism_net`.
add_library(prism_io STATIC
  src/io/io_event_loop.cpp
)
target_link_libraries(prism_io
  PUBLIC
    prism_core
  PRIVATE
    prism_libuv
    prism_warnings
)

# Rootless cross-platform user-mode IPv4 NAT, DHCP, DNS, and TCP `hostfwd` (`libslirp`).
add_library(prism_net STATIC
  src/net/net_config.cpp
  src/net/user_net_backend.cpp
)
target_link_libraries(prism_net
  PUBLIC
    prism_core
    prism_devices
    prism_io
  PRIVATE
    PkgConfig::SLIRP
    prism_warnings
)

# Full-system QEMU `virt` machine orchestration, JIT/IR engines, and SMP runtime.
add_library(prism_machine STATIC
  src/machine/execution_engine.cpp
  src/machine/gdb_adapter.cpp
  src/machine/gdb_session_controller.cpp
  src/machine/hart_context.cpp
  src/machine/host_console.cpp
  src/machine/machine.cpp
  src/machine/smp_coordinator.cpp
  src/machine/virt_board.cpp
)
target_link_libraries(prism_machine
  PUBLIC
    prism_core
    prism_fs
    prism_io
    prism_net
  PRIVATE
    prism_debug
    prism_devices
    prism_frontend
    prism_ir
    prism_jit
    prism_loader
    prism_mmu
    prism_runtime
    prism_warnings
    spdlog::spdlog
)
# HTIF `tohost` polling uses `std::atomic_ref<uint64_t>` over `uint8_t`-backed DRAM.
target_compile_options(prism_machine PRIVATE -fno-strict-aliasing)

# Top-level full-system RISC-V emulator executable.
add_executable(prism-rv
  src/main.cpp
)
target_link_libraries(prism-rv PRIVATE
  CLI11::CLI11
  prism_machine
  prism_warnings
)

enable_testing()
include(GoogleTest)

# Helper registering a layered unit-test binary linked strictly against the
# minimal library slice for its architectural layer so missing dependencies
# surface at link time rather than hiding behind a monolithic test binary.
function(prism_add_unit_test_target TARGET_NAME)
  cmake_parse_arguments(ARG "NO_STRICT_ALIASING" "" "SOURCES;LIBS" ${ARGN})

  add_executable(${TARGET_NAME} ${ARG_SOURCES})
  target_include_directories(${TARGET_NAME} PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/tests
  )
  if(ARG_NO_STRICT_ALIASING)
    # Required by targets whose tests or headers inspect `uint8_t`-backed DRAM
    # or shared memory buffers through `std::atomic_ref` (e.g., VirtIO rings,
    # MMU/SMP memory helpers, and HTIF `tohost` polling).
    target_compile_options(${TARGET_NAME} PRIVATE -fno-strict-aliasing)
  endif()
  target_link_libraries(${TARGET_NAME} PRIVATE
    ${ARG_LIBS}
    prism_warnings
    GTest::gtest_main
  )
  gtest_discover_tests(${TARGET_NAME})
endfunction()

# Layer 0/1/2 base tests: core CPU/CSR/trap/FP semantics and disassembler checks.
prism_add_unit_test_target(prism_core_tests
  NO_STRICT_ALIASING
  SOURCES
    tests/unit/test_core.cpp
    tests/unit/test_csr_trap.cpp
    tests/unit/test_fp_helpers.cpp
  LIBS
    prism_core
    prism_runtime
    prism_mmu
    prism_debug
)

# Layer 1/2 IR and frontend tests: SSA IR verifier/interpreter, decoder, and TB translators.
prism_add_unit_test_target(prism_frontend_ir_tests
  SOURCES
    tests/unit/test_ir.cpp
    tests/unit/test_decoder.cpp
    tests/unit/test_translators.cpp
    tests/unit/test_translator_tb.cpp
  LIBS
    prism_frontend
    prism_runtime
)

# Layer 1/2 MMU tests: Sv39/Sv48 page-table walker, SoftTLB, and side-effect-free debug peek.
prism_add_unit_test_target(prism_mmu_tests
  NO_STRICT_ALIASING
  SOURCES
    tests/unit/test_mmu_tlb.cpp
  LIBS
    prism_mmu
    prism_devices
)

# Layer 2 JIT tests: register allocator, host code cache/trampoline/backend, TB chaining,
# and SMP shared TB store. Only this test target links `asmjit::asmjit` directly.
prism_add_unit_test_target(prism_jit_tests
  SOURCES
    tests/unit/test_reg_alloc.cpp
    tests/unit/test_jit_runtime.cpp
    tests/unit/test_chaining.cpp
    tests/unit/test_shared_tb_store.cpp
  LIBS
    prism_jit
    prism_frontend
    prism_runtime
    prism_mmu
    asmjit::asmjit
)

# Layer 2/3 peripheral, VirtIO-FS, and networking tests (`prism_net` transitively
# exposes `prism_core`, `prism_devices`, `prism_fs`, `prism_mmu`, and `prism_io`).
prism_add_unit_test_target(prism_devices_fs_net_tests
  NO_STRICT_ALIASING
  SOURCES
    tests/unit/test_devices.cpp
    tests/unit/test_virtio_fs.cpp
    tests/unit/test_net.cpp
  LIBS
    prism_net
)

# Layer 4 full-machine, ELF/FDT boot, SMP coordinator, and GDB remote stub tests.
prism_add_unit_test_target(prism_machine_gdb_tests
  NO_STRICT_ALIASING
  SOURCES
    tests/unit/test_fdt_boot.cpp
    tests/unit/test_gdb_stub.cpp
    tests/unit/test_machine_components.cpp
    tests/unit/test_machine_elf.cpp
    tests/unit/test_smp.cpp
  LIBS
    prism_machine
    prism_debug
    prism_devices
    prism_isa_codegen
    prism_jit
    prism_loader
    prism_mmu
    prism_runtime
    elfio::elfio
)

add_executable(prism_diff_tests
  tests/diff/test_ir_vs_jit.cpp
)
target_include_directories(prism_diff_tests PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/tests
)
target_link_libraries(prism_diff_tests PRIVATE
  prism_debug
  prism_frontend
  prism_jit
  prism_runtime
  prism_warnings
  GTest::gtest_main
)

gtest_discover_tests(prism_diff_tests)
