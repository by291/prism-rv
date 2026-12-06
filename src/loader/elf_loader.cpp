// =============================================================================
// loader/elf_loader.cpp — RV64 ELF64 Executable Loader Implementation
// =============================================================================

#include "loader/elf_loader.hpp"

#include <cstdint>
#include <cstring>
#include <limits>
#include <string>

#include <fmt/format.h>
#include <elfio/elfio.hpp>

namespace prism {

Result<LoadedElf> LoadElf64(const std::string& path, AddressSpace& bus) {
    ELFIO::elfio reader;
    if (!reader.load(path)) {
        return Status::Errorf(ErrorCode::IO_ERROR, "LoadElf64: failed to load ELF file '{}'", path);
    }

    if (reader.get_class() != ELFIO::ELFCLASS64) {
        return Status::Errorf(ErrorCode::ELF_ERROR, "LoadElf64: '{}' is not an ELF64 executable",
                              path);
    }
    if (reader.get_encoding() != ELFIO::ELFDATA2LSB) {
        return Status::Errorf(ErrorCode::ELF_ERROR,
                              "LoadElf64: '{}' is not little-endian (ELFDATA2LSB)", path);
    }
    if (reader.get_machine() != ELFIO::EM_RISCV) {
        return Status::Errorf(ErrorCode::ELF_ERROR,
                              "LoadElf64: '{}' is not a RISC-V ELF (machine={})", path,
                              reader.get_machine());
    }

    for (const auto& seg : reader.segments) {
        if (seg == nullptr || seg->get_type() != ELFIO::PT_LOAD) {
            continue;
        }

        const uint64_t memsz = seg->get_memory_size();
        const uint64_t filesz = seg->get_file_size();
        if (memsz == 0ULL) {
            continue;
        }
        if (filesz > memsz) {
            return Status::Errorf(ErrorCode::ELF_ERROR,
                                  "LoadElf64: PT_LOAD segment in '{}' has p_filesz ({}) > p_memsz "
                                  "({})",
                                  path, filesz, memsz);
        }
        if (memsz > std::numeric_limits<size_t>::max()) {
            return Status::Errorf(ErrorCode::ELF_ERROR,
                                  "LoadElf64: PT_LOAD segment in '{}' exceeds host size_t", path);
        }

        // Prefer `p_paddr` (used by bare-metal/riscv-tests and xv6); fall back to
        // `p_vaddr` if `p_paddr == 0`.
        Addr paddr = seg->get_physical_address();
        if (paddr == 0ULL) {
            paddr = seg->get_virtual_address();
        }

        uint8_t* const dst = bus.DramHostPtr(paddr, static_cast<size_t>(memsz));
        if (dst == nullptr) {
            return Status::Errorf(
                ErrorCode::ELF_ERROR,
                "LoadElf64: PT_LOAD segment [0x{:x}, +0x{:x}) in '{}' falls outside guest DRAM "
                "[0x{:x}, +0x{:x})",
                paddr, memsz, path, bus.DramBase(), bus.DramSize());
        }

        if (filesz > 0ULL) {
            const char* const payload = seg->get_data();
            if (payload == nullptr) {
                return Status::Errorf(ErrorCode::ELF_ERROR,
                                      "LoadElf64: failed to read PT_LOAD segment data in '{}'",
                                      path);
            }
            std::memcpy(dst, payload, static_cast<size_t>(filesz));
        }

        if (memsz > filesz) {
            std::memset(dst + filesz, 0, static_cast<size_t>(memsz - filesz));
        }
    }

    LoadedElf loaded{};
    loaded.entry_pc = static_cast<Addr>(reader.get_entry());

    // Scan static symbol tables (`SHT_SYMTAB`) for HTIF `tohost` symbol.
    for (const auto& sec : reader.sections) {
        if (sec == nullptr || sec->get_type() != ELFIO::SHT_SYMTAB) {
            continue;
        }

        ELFIO::const_symbol_section_accessor symbols(reader, sec.get());
        ELFIO::Elf64_Addr sym_value = 0;
        ELFIO::Elf_Xword sym_size = 0;
        unsigned char bind = 0;
        unsigned char type = 0;
        ELFIO::Elf_Half shndx = 0;
        unsigned char other = 0;
        if (symbols.get_symbol("tohost", sym_value, sym_size, bind, type, shndx, other)) {
            loaded.tohost_addr = static_cast<Addr>(sym_value);
            break;
        }
    }

    return loaded;
}

}  // namespace prism
