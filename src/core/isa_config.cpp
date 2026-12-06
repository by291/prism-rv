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

std::string to_lower_ascii(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());

    for (const unsigned char ch : sv) {
        out.push_back(static_cast<char>(std::tolower(ch)));
    }

    return out;
}

std::vector<std::string_view> split_underscores(std::string_view sv) {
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

constexpr uint64_t ext_bit(IsaExt ext) noexcept {
    return uint64_t{1} << static_cast<uint32_t>(ext);
}

constexpr uint64_t misa_letter_bit(char letter) noexcept {
    return uint64_t{1} << static_cast<uint32_t>(letter - 'A');
}

void enable_single_letter_ext(IsaConfig& cfg, char letter) {
    switch (letter) {
        case 'i':
            cfg.enable(IsaExt::I);
            return;
        case 'm':
            cfg.enable(IsaExt::M);
            return;
        case 'a':
            cfg.enable(IsaExt::A);
            return;
        case 'c':
            cfg.enable(IsaExt::C);
            return;
        case 'f':
            cfg.enable(IsaExt::F);
            return;
        case 'd':
            cfg.enable(IsaExt::D);
            return;
        case 'v':
            cfg.enable(IsaExt::V);
            return;
        case 'g':
            // Per the RISC-V Unprivileged Spec, `G` is shorthand for IMAFD + Zicsr + Zifencei.
            cfg.enable(IsaExt::I);
            cfg.enable(IsaExt::M);
            cfg.enable(IsaExt::A);
            cfg.enable(IsaExt::F);
            cfg.enable(IsaExt::D);
            cfg.enable(IsaExt::Zicsr);
            cfg.enable(IsaExt::Zifencei);
            return;
        default:
            throw std::invalid_argument(std::string("Unsupported single-letter RV64 extension: '") +
                                        letter + "'");
    }
}

void enable_multi_letter_ext(IsaConfig& cfg, std::string_view token) {
    if (token == "zicsr") {
        cfg.enable(IsaExt::Zicsr);
    } else if (token == "zifencei") {
        cfg.enable(IsaExt::Zifencei);
    } else if (token == "zicntr") {
        cfg.enable(IsaExt::Zicntr);
    } else if (token == "sstc") {
        cfg.enable(IsaExt::Sstc);
    } else if (token == "zbb") {
        cfg.enable(IsaExt::Zbb);
    } else {
        throw std::invalid_argument("Unsupported multi-letter RV64 extension: " +
                                    std::string(token));
    }
}

}  // namespace

IsaConfig IsaConfig::parse(std::string_view isa_str) {
    const std::string lower = to_lower_ascii(isa_str);
    if (lower.size() <= 4 || lower.compare(0, 4, "rv64") != 0) {
        throw std::invalid_argument("ISA string must begin with 'rv64' and include base ISA: " +
                                    std::string(isa_str));
    }

    const std::vector<std::string_view> tokens =
        split_underscores(std::string_view(lower).substr(4));
    if (tokens.empty() || tokens.front().empty()) {
        throw std::invalid_argument("ISA string is missing base extension letters: " +
                                    std::string(isa_str));
    }

    IsaConfig cfg;

    // Token 0 carries the unseparated single-letter standard extensions (e.g., "imac" or "gc").
    for (const char ch : tokens.front()) {
        enable_single_letter_ext(cfg, ch);
    }

    if (!cfg.has(IsaExt::I)) {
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
            enable_single_letter_ext(cfg, tokens[idx].front());
        } else {
            enable_multi_letter_ext(cfg, tokens[idx]);
        }
    }

    return cfg;
}

bool IsaConfig::has(IsaExt ext) const noexcept {
    return (ext_mask_ & ext_bit(ext)) != 0;
}

void IsaConfig::set(IsaExt ext, bool enabled) noexcept {
    const uint64_t bit = ext_bit(ext);
    if (enabled) {
        ext_mask_ |= bit;
    } else {
        ext_mask_ &= ~bit;
    }
}

uint64_t IsaConfig::misa_value() const noexcept {
    // MXL = 2 in bits [63:62] encodes 64-bit XLEN (RV64) per RISC-V Privileged Spec §3.1.1.
    uint64_t misa = uint64_t{2} << 62;

    if (has(IsaExt::A)) {
        misa |= misa_letter_bit('A');
    }
    if (has(IsaExt::C)) {
        misa |= misa_letter_bit('C');
    }
    if (has(IsaExt::D)) {
        misa |= misa_letter_bit('D');
    }
    if (has(IsaExt::F)) {
        misa |= misa_letter_bit('F');
    }
    if (has(IsaExt::I)) {
        misa |= misa_letter_bit('I');
    }
    if (has(IsaExt::M)) {
        misa |= misa_letter_bit('M');
    }
    if (has(IsaExt::V)) {
        misa |= misa_letter_bit('V');
    }

    // Supervisor and User privilege modes are represented directly in `misa` bits
    // 'S' (18) and 'U' (20) rather than as instruction-set `IsaExt` entries.
    if (has_supervisor_) {
        misa |= misa_letter_bit('S');
    }
    if (has_user_) {
        misa |= misa_letter_bit('U');
    }

    return misa;
}

}  // namespace prism
