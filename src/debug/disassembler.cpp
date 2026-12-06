// =============================================================================
// debug/disassembler.cpp — Capstone RV64 & ARM64 Disassembler Implementation
// =============================================================================

#include "debug/disassembler.hpp"

#include <capstone/capstone.h>
#include <fmt/format.h>

#include <string>

namespace prism {
namespace {

struct CapstoneHandleGuard {
    csh handle = 0;

    ~CapstoneHandleGuard() {
        if (handle != 0) {
            cs_close(&handle);
        }
    }
};

Result<std::string> DisassembleBuffer(cs_arch arch, cs_mode mode, const uint8_t* code, size_t size,
                                      uint64_t start_addr) {
    if (code == nullptr || size == 0) {
        return std::string{};
    }

    CapstoneHandleGuard guard{};
    const cs_err open_err = cs_open(arch, mode, &guard.handle);
    if (open_err != CS_ERR_OK) {
        return Status::Errorf(ErrorCode::INTERNAL_ERROR, "Disassembler: cs_open failed: {}",
                              cs_strerror(open_err));
    }

    // Keep disassembling across unrecognized words/padding rather than aborting early.
    (void)cs_option(guard.handle, CS_OPT_SKIPDATA, CS_OPT_ON);

    cs_insn* insns = nullptr;
    const size_t count = cs_disasm(guard.handle, code, size, start_addr, 0, &insns);
    if (count == 0) {
        const cs_err err = cs_errno(guard.handle);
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
    const cs_mode mode = static_cast<cs_mode>(CS_MODE_RISCV64 | CS_MODE_RISCVC);
    return DisassembleBuffer(CS_ARCH_RISCV, mode, code, size, start_pc);
}

Result<std::string> Disassembler::DisassembleArm64(const uint8_t* code, size_t size,
                                                   uint64_t start_addr) {
    return DisassembleBuffer(CS_ARCH_ARM64, CS_MODE_ARM, code, size, start_addr);
}

}  // namespace prism
