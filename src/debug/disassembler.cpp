// =============================================================================
// debug/disassembler.cpp — Capstone RV64 & ARM64 Disassembler Implementation
// =============================================================================

#include "debug/disassembler.hpp"

#include <capstone/capstone.h>
#include <fmt/format.h>

#include <stdexcept>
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

std::string disassemble_buffer(cs_arch arch, cs_mode mode, const uint8_t* code, size_t size,
                               uint64_t start_addr) {
    if (code == nullptr || size == 0) {
        return {};
    }

    CapstoneHandleGuard guard{};
    const cs_err open_err = cs_open(arch, mode, &guard.handle);
    if (open_err != CS_ERR_OK) {
        throw std::runtime_error(std::string("Disassembler: cs_open failed: ") +
                                 cs_strerror(open_err));
    }

    // Keep disassembling across unrecognized words/padding rather than aborting early.
    (void)cs_option(guard.handle, CS_OPT_SKIPDATA, CS_OPT_ON);

    cs_insn* insns = nullptr;
    const size_t count = cs_disasm(guard.handle, code, size, start_addr, 0, &insns);
    if (count == 0) {
        const cs_err err = cs_errno(guard.handle);
        if (err != CS_ERR_OK) {
            throw std::runtime_error(std::string("Disassembler: cs_disasm failed: ") +
                                     cs_strerror(err));
        }
        return {};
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

std::string Disassembler::disassemble_rv64(const uint8_t* code, size_t size, Addr start_pc) {
    const cs_mode mode = static_cast<cs_mode>(CS_MODE_RISCV64 | CS_MODE_RISCVC);
    return disassemble_buffer(CS_ARCH_RISCV, mode, code, size, start_pc);
}

std::string Disassembler::disassemble_arm64(const uint8_t* code, size_t size, uint64_t start_addr) {
    return disassemble_buffer(CS_ARCH_ARM64, CS_MODE_ARM, code, size, start_addr);
}

}  // namespace prism
