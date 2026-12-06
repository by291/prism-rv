// =============================================================================
// core/isa_config.cpp — RV64 ISA String Parser & `misa` Bitmask Computation
// =============================================================================

#include "core/isa_config.hpp"

#include <cctype>
#include <stdexcept>
#include <string>
#include <vector>

namespace prism {
namespace {

std::string ToLowerAscii(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());

    for (const unsigned char ch : sv) {
        out.push_back(static_cast<char>(std::tolower(ch)));
    }

    return out;
}

std::vector<std::string_view> SplitUnderscores(std::string_view sv) {
    std::vector<std::string_view> tokens;
    std::size_t start = 0;

    while (start <= sv.size()) {
        const std::size_t pos = sv.find('_', start);
        if (pos == std::string_view::npos) {
            tokens.push_back(sv.substr(start));
            break;
        }

        tokens.push_back(sv.substr(start, pos - start));
        start = pos + 1;
    }

    return tokens;
}

constexpr uint64_t ExtBit(IsaExt ext) noexcept {
    return uint64_t{1} << static_cast<uint32_t>(ext);
}

constexpr uint64_t MisaLetterBit(char letter) noexcept {
    return uint64_t{1} << static_cast<uint32_t>(letter - 'A');
}

void EnableSingleLetterExt(IsaConfig& cfg, char letter) {
    switch (letter) {
        case 'i':
            cfg.Enable(IsaExt::I);
            return;
        case 'm':
            cfg.Enable(IsaExt::M);
            return;
        case 'a':
            cfg.Enable(IsaExt::A);
            return;
        case 'c':
            cfg.Enable(IsaExt::C);
            return;
        case 'f':
            cfg.Enable(IsaExt::F);
            return;
        case 'd':
            cfg.Enable(IsaExt::D);
            return;
        case 'v':
            cfg.Enable(IsaExt::V);
            return;
        case 'g':
            // Per the RISC-V Unprivileged Spec, `G` is shorthand for IMAFD + Zicsr + Zifencei.
            cfg.Enable(IsaExt::I);
            cfg.Enable(IsaExt::M);
            cfg.Enable(IsaExt::A);
            cfg.Enable(IsaExt::F);
            cfg.Enable(IsaExt::D);
            cfg.Enable(IsaExt::Zicsr);
            cfg.Enable(IsaExt::Zifencei);
            return;
        default:
            throw std::invalid_argument(std::string("Unsupported single-letter RV64 extension: '") +
                                        letter + "'");
    }
}

void EnableMultiLetterExt(IsaConfig& cfg, std::string_view token) {
    if (token == "zicsr") {
        cfg.Enable(IsaExt::Zicsr);
    } else if (token == "zifencei") {
        cfg.Enable(IsaExt::Zifencei);
    } else if (token == "zicntr") {
        cfg.Enable(IsaExt::Zicntr);
    } else if (token == "sstc") {
        cfg.Enable(IsaExt::Sstc);
    } else if (token == "zbb") {
        cfg.Enable(IsaExt::Zbb);
    } else {
        throw std::invalid_argument("Unsupported multi-letter RV64 extension: " +
                                    std::string(token));
    }
}

}  // namespace

IsaConfig IsaConfig::Parse(std::string_view isa_str) {
    const std::string lower = ToLowerAscii(isa_str);
    if (lower.size() <= 4 || lower.compare(0, 4, "rv64") != 0) {
        throw std::invalid_argument("ISA string must begin with 'rv64' and include base ISA: " +
                                    std::string(isa_str));
    }

    const std::vector<std::string_view> tokens =
        SplitUnderscores(std::string_view(lower).substr(4));
    if (tokens.empty() || tokens.front().empty()) {
        throw std::invalid_argument("ISA string is missing base extension letters: " +
                                    std::string(isa_str));
    }

    IsaConfig cfg;

    // Token 0 carries the unseparated single-letter standard extensions (e.g., "imac" or "gc").
    for (const char ch : tokens.front()) {
        EnableSingleLetterExt(cfg, ch);
    }

    if (!cfg.Has(IsaExt::I)) {
        throw std::invalid_argument("RV64 ISA string must include base integer ISA 'i' or 'g': " +
                                    std::string(isa_str));
    }

    // Subsequent underscore-separated tokens specify multi-letter Z*/S* extensions
    // (or an underscore-separated single-letter extension such as `_v`).
    for (std::size_t idx = 1; idx < tokens.size(); ++idx) {
        if (tokens[idx].empty()) {
            throw std::invalid_argument("ISA string contains empty extension segment: " +
                                        std::string(isa_str));
        }

        if (tokens[idx].size() == 1) {
            EnableSingleLetterExt(cfg, tokens[idx].front());
        } else {
            EnableMultiLetterExt(cfg, tokens[idx]);
        }
    }

    return cfg;
}

bool IsaConfig::Has(IsaExt ext) const noexcept {
    return (ext_mask_ & ExtBit(ext)) != 0;
}

void IsaConfig::Set(IsaExt ext, bool enabled) noexcept {
    const uint64_t bit = ExtBit(ext);
    if (enabled) {
        ext_mask_ |= bit;
    } else {
        ext_mask_ &= ~bit;
    }
}

uint64_t IsaConfig::MisaValue() const noexcept {
    // MXL = 2 in bits [63:62] encodes 64-bit XLEN (RV64) per RISC-V Privileged Spec §3.1.1.
    uint64_t misa = uint64_t{2} << 62;

    if (Has(IsaExt::A)) {
        misa |= MisaLetterBit('A');
    }
    if (Has(IsaExt::C)) {
        misa |= MisaLetterBit('C');
    }
    if (Has(IsaExt::D)) {
        misa |= MisaLetterBit('D');
    }
    if (Has(IsaExt::F)) {
        misa |= MisaLetterBit('F');
    }
    if (Has(IsaExt::I)) {
        misa |= MisaLetterBit('I');
    }
    if (Has(IsaExt::M)) {
        misa |= MisaLetterBit('M');
    }
    if (Has(IsaExt::V)) {
        misa |= MisaLetterBit('V');
    }

    // Supervisor and User privilege modes are represented directly in `misa` bits
    // 'S' (18) and 'U' (20) rather than as instruction-set `IsaExt` entries.
    if (has_supervisor_) {
        misa |= MisaLetterBit('S');
    }
    if (has_user_) {
        misa |= MisaLetterBit('U');
    }

    return misa;
}

}  // namespace prism
