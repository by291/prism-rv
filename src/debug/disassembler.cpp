// =============================================================================
// debug/disassembler.cpp — Capstone RV64, ARM64, & x86_64 Disassembler
// =============================================================================
//
// Caches one lazily initialized RAII Capstone handle per `(arch, mode)` inside
// `thread_local` storage so repeated `--dump-asm` or diagnostic calls avoid
// repeated `cs_open`/`cs_close` allocations while remaining lock-free and
// leak-free across multi-hart / multi-threaded execution.
// =============================================================================

#include "debug/disassembler.hpp"

#include <capstone/capstone.h>
#include <fmt/format.h>

#include <string>

namespace prism {
namespace {

// Thread-local RAII wrapper owning a single configured Capstone handle.
// Opens the handle once on first use in a thread and closes it automatically
// via `cs_close` when the owning thread exits.
class CapstoneHandleGuard {
 public:
  CapstoneHandleGuard(cs_arch arch, cs_mode mode) noexcept {
    init_err_ = cs_open(arch, mode, &handle_);
    if (init_err_ == CS_ERR_OK) {
      // Keep disassembling across unrecognized words/padding rather than aborting early.
      init_err_ = cs_option(handle_, CS_OPT_SKIPDATA, CS_OPT_ON);
    }
  }

  ~CapstoneHandleGuard() {
    if (handle_ != 0) {
      cs_close(&handle_);
    }
  }

  CapstoneHandleGuard(const CapstoneHandleGuard&) = delete;
  CapstoneHandleGuard& operator=(const CapstoneHandleGuard&) = delete;
  CapstoneHandleGuard(CapstoneHandleGuard&&) = delete;
  CapstoneHandleGuard& operator=(CapstoneHandleGuard&&) = delete;

  csh Handle() const noexcept { return handle_; }
  cs_err InitError() const noexcept { return init_err_; }

 private:
  csh handle_ = 0;
  cs_err init_err_ = CS_ERR_OK;
};

Result<std::string> DisassembleWithHandle(const CapstoneHandleGuard& guard, const uint8_t* code,
                                          size_t size, uint64_t start_addr) {
  if (code == nullptr || size == 0) {
    return std::string{};
  }

  if (guard.InitError() != CS_ERR_OK) {
    return Status::Errorf(ErrorCode::INTERNAL_ERROR, "Disassembler: Capstone init failed: {}",
                          cs_strerror(guard.InitError()));
  }

  cs_insn* insns = nullptr;
  const size_t count = cs_disasm(guard.Handle(), code, size, start_addr, 0, &insns);
  if (count == 0) {
    const cs_err err = cs_errno(guard.Handle());
    if (err != CS_ERR_OK) {
      return Status::Errorf(ErrorCode::INTERNAL_ERROR, "Disassembler: cs_disasm failed: {}",
                            cs_strerror(err));
    }
    return std::string{};
  }

  std::string out;
  out.reserve(count * 48);
  for (size_t i = 0; i < count; ++i) {
    const cs_insn& insn = insns[i];
    if (insn.op_str[0] != '\0') {
      out += fmt::format("0x{:016x}:  {:<8} {}\n", insn.address, insn.mnemonic, insn.op_str);
    } else {
      out += fmt::format("0x{:016x}:  {}\n", insn.address, insn.mnemonic);
    }
  }

  cs_free(insns, count);
  return out;
}

}  // namespace

Result<std::string> Disassembler::DisassembleRv64(const uint8_t* code, size_t size, Addr start_pc) {
  thread_local const CapstoneHandleGuard kRv64Handle(
      CS_ARCH_RISCV, static_cast<cs_mode>(CS_MODE_RISCV64 | CS_MODE_RISCVC));
  return DisassembleWithHandle(kRv64Handle, code, size, start_pc);
}

Result<std::string> Disassembler::DisassembleArm64(const uint8_t* code, size_t size,
                                                   uint64_t start_addr) {
  thread_local const CapstoneHandleGuard kArm64Handle(CS_ARCH_ARM64, CS_MODE_ARM);
  return DisassembleWithHandle(kArm64Handle, code, size, start_addr);
}

Result<std::string> Disassembler::DisassembleX86_64(const uint8_t* code, size_t size,
                                                    uint64_t start_addr) {
  thread_local const CapstoneHandleGuard kX86_64Handle(CS_ARCH_X86, CS_MODE_64);
  return DisassembleWithHandle(kX86_64Handle, code, size, start_addr);
}

Result<std::string> Disassembler::DisassembleHost(HostArch arch, const uint8_t* code, size_t size,
                                                  uint64_t start_addr) {
  switch (arch) {
    case HostArch::ARM64:
      return DisassembleArm64(code, size, start_addr);
    case HostArch::X86_64:
      return DisassembleX86_64(code, size, start_addr);
  }

  return Status::Errorf(ErrorCode::INVALID_ARGUMENT, "Disassembler: unsupported HostArch {}",
                        static_cast<unsigned>(arch));
}

}  // namespace prism
