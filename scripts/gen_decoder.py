#!/usr/bin/env python3
"""Generate RV64 opcode, decode table, and typed test assembler headers.

Reads the declarative 32-bit RV64 ISA specification (`src/frontend/rv64_isa.def`),
validates every instruction entry against architectural bit-field and pairwise
disjointness invariants, and conditionally writes up to three C++20 headers:

1. `frontend/rv64_opcodes_gen.hpp`
   - `prism::RvOpcode` (`ILLEGAL = 0` + all defined instructions)
   - `prism::kRvOpcodeCount`
   - `prism::kRvOpcodeNames`
   - `prism::RvOpcodeName(RvOpcode)`

2. `frontend/rv64_decode_table_gen.hpp`
   - `prism::kAllDecodeEntries` (`std::array<DecodeEntry, N>`)

3. `tests/rv64_asm_gen.hpp`
   - Typed `constexpr uint32_t` encoders in `namespace prism::test_asm`
     covering every instruction with unsigned-safe bit operations.

Zero third-party dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import re
import sys
import tempfile

# =============================================================================
# Architectural Constants & Enum Allowlists
# =============================================================================

VALID_GROUPS: frozenset[str] = frozenset(
    {
        "RVI",
        "RVM",
        "RVA",
        "RVB",
        "RVF",
        "RVD",
        "ZICSR",
        "PRIV",
    }
)

VALID_EXTS: frozenset[str] = frozenset(
    {
        "I",
        "M",
        "A",
        "F",
        "D",
        "C",
        "ZICSR",
        "ZIFENCEI",
        "ZICNTR",
        "SSTC",
        "ZBA",
        "ZBB",
        "ZBC",
        "ZBS",
        "ZICOND",
        "ZICBOM",
        "ZICBOZ",
    }
)

VALID_FORMATS: frozenset[str] = frozenset(
    {
        "R",
        "I",
        "I_SHAMT6",
        "I_SHAMT5",
        "S",
        "B",
        "U",
        "J",
        "AMO",
        "CSR",
        "FENCE",
        "RS1_RS2",
        "R_RM",
        "R4",
        "NONE",
    }
)

# Canonical RISC-V 32-bit instruction field masks (bit 0 = LSB, bit 31 = MSB).
OPCODE_MASK = 0x0000007F  # [6:0]
RD_MASK = 0x00000F80      # [11:7]
FUNCT3_MASK = 0x00007000  # [14:12] (also FP rounding mode `rm`)
RS1_MASK = 0x000F8000     # [19:15]
RS2_MASK = 0x01F00000     # [24:20] (also 5-bit `shamt`)
SHAMT6_MASK = 0x03F00000  # [25:20]
AQRL_MASK = 0x06000000    # [26:25] (also R4 FP `fmt`)
FUNCT7_MASK = 0xFE000000  # [31:25]
FUNCT6_MASK = 0xFC000000  # [31:26]
IMM12_MASK = 0xFFF00000   # [31:20] (I-imm, CSR addr, FENCE {fm,pred,succ})
IMM20_MASK = 0xFFFFF000   # [31:12] (U-imm, J-imm)
RS3_MASK = 0xF8000000     # [31:27]

_MNEMONIC_RE = re.compile(r"^[a-z][a-z0-9]*(?:\.[a-z0-9]+)*$")


# =============================================================================
# Data Model & Exceptions
# =============================================================================


class ValidationError(Exception):
    """Raised when one or more `.def` syntax or semantic invariants fail."""


@dataclass(frozen=True)
class IsaEntry:
    """Parsed 32-bit RV64 instruction record from `rv64_isa.def`."""

    line_no: int
    source_path: str
    mnemonic: str
    pattern: str
    mask: int
    match: int
    group: str
    ext: str
    inst_format: str
    opcode_name: str
    asm_name: str


def derive_opcode_name(mnemonic: str) -> str:
    """Convert canonical lowercase mnemonic (e.g. `add.uw`) to `RvOpcode` (`ADD_UW`)."""
    return mnemonic.upper().replace(".", "_")


def derive_asm_name(mnemonic: str) -> str:
    """Convert canonical lowercase mnemonic (e.g. `fmv.x.w`) to PascalCase (`FmvXW`)."""
    return "".join(part.capitalize() for part in mnemonic.split("."))


# =============================================================================
# Parsing
# =============================================================================


def parse_bit_pattern(
    raw_pattern: str,
    loc: str,
    mnemonic: str,
) -> tuple[int, int]:
    """Parse a 32-bit MSB-to-LSB bit pattern (`0`, `1`, `.`, optional `_`).

    Returns `(mask, match)` as 32-bit unsigned integers.
    """
    stripped = raw_pattern.replace("_", "")
    if len(stripped) != 32:
        raise ValidationError(
            f"{loc}: '{mnemonic}' pattern '{raw_pattern}' has {len(stripped)} bits "
            f"(expected exactly 32 bits after stripping '_')"
        )

    mask = 0
    match = 0
    for idx, ch in enumerate(stripped):
        bit_pos = 31 - idx
        if ch == "0":
            mask |= 1 << bit_pos
        elif ch == "1":
            mask |= 1 << bit_pos
            match |= 1 << bit_pos
        elif ch == ".":
            continue
        else:
            raise ValidationError(
                f"{loc}: '{mnemonic}' pattern '{raw_pattern}' contains invalid "
                f"character '{ch}' at bit {bit_pos} (allowed: '0', '1', '.', '_')"
            )

    return mask, match


def parse_isa_def(path: Path) -> list[IsaEntry]:
    """Parse all instruction entries from a `.def` file.

    Enforces syntax, field arity, mnemonic format, bit-pattern integrity, and
    known enum identifiers, aggregating all parse errors before raising.
    """
    text = path.read_text(encoding="utf-8")
    source_label = str(path)
    entries: list[IsaEntry] = []
    errors: list[str] = []

    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        # Strip `# ...` comments (full-line or trailing) and whitespace.
        code = raw_line.split("#", 1)[0].strip()
        if not code:
            continue

        loc = f"{source_label}:{line_no}"
        tokens = code.split()
        if len(tokens) != 5:
            errors.append(
                f"{loc}: expected exactly 5 fields "
                f"(mnemonic pattern group ext format), got {len(tokens)}: {code!r}"
            )
            continue

        mnemonic, raw_pattern, group, ext, inst_format = tokens

        if not _MNEMONIC_RE.match(mnemonic):
            errors.append(
                f"{loc}: invalid mnemonic '{mnemonic}' "
                f"(must match ^[a-z][a-z0-9.]*$)"
            )
            continue

        if group not in VALID_GROUPS:
            errors.append(
                f"{loc}: '{mnemonic}' uses unknown InstGroup '{group}' "
                f"(valid: {', '.join(sorted(VALID_GROUPS))})"
            )

        if ext not in VALID_EXTS:
            errors.append(
                f"{loc}: '{mnemonic}' uses unknown IsaExt '{ext}' "
                f"(valid: {', '.join(sorted(VALID_EXTS))})"
            )

        if inst_format not in VALID_FORMATS:
            errors.append(
                f"{loc}: '{mnemonic}' uses unknown InstFormat '{inst_format}' "
                f"(valid: {', '.join(sorted(VALID_FORMATS))})"
            )

        try:
            mask, match = parse_bit_pattern(raw_pattern, loc, mnemonic)
        except ValidationError as exc:
            errors.append(str(exc))
            continue

        entries.append(
            IsaEntry(
                line_no=line_no,
                source_path=source_label,
                mnemonic=mnemonic,
                pattern=raw_pattern,
                mask=mask,
                match=match,
                group=group,
                ext=ext,
                inst_format=inst_format,
                opcode_name=derive_opcode_name(mnemonic),
                asm_name=derive_asm_name(mnemonic),
            )
        )

    if errors:
        raise ValidationError("\n".join(errors))

    if not entries:
        raise ValidationError(f"{source_label}: no instruction entries found")

    return entries


# =============================================================================
# Semantic Validation
# =============================================================================


def _check_format_vs_mask(entry: IsaEntry) -> list[str]:
    """Verify an entry's bitmask is consistent with its declared `InstFormat`."""
    errors: list[str] = []
    loc = f"{entry.source_path}:{entry.line_no}"
    fmt = entry.inst_format
    mask = entry.mask

    def require_unmasked(field_mask: int, field_name: str) -> None:
        if (mask & field_mask) != 0:
            errors.append(
                f"{loc}: '{entry.mnemonic}' ({fmt}) fixes bits inside variable "
                f"field {field_name} (mask=0x{mask:08X}, field=0x{field_mask:08X})"
            )

    def require_fixed(field_mask: int, field_name: str) -> None:
        if (mask & field_mask) != field_mask:
            errors.append(
                f"{loc}: '{entry.mnemonic}' ({fmt}) leaves bits unfixed inside "
                f"required fixed field {field_name} (mask=0x{mask:08X}, field=0x{field_mask:08X})"
            )

    def require_all_or_nothing(field_mask: int, field_name: str) -> None:
        masked = mask & field_mask
        if masked != 0 and masked != field_mask:
            errors.append(
                f"{loc}: '{entry.mnemonic}' ({fmt}) partially fixes {field_name} "
                f"(must be either completely unmasked or completely fixed; "
                f"mask=0x{mask:08X}, field=0x{field_mask:08X})"
            )

    if fmt == "R":
        require_unmasked(RD_MASK, "rd[11:7]")
        require_unmasked(RS1_MASK, "rs1[19:15]")
        require_all_or_nothing(RS2_MASK, "rs2[24:20]")
    elif fmt == "I":
        require_unmasked(RS1_MASK, "rs1[19:15]")
        std_i = (mask & RD_MASK) == 0 and (mask & IMM12_MASK) == 0
        cbo_i = (mask & RD_MASK) == RD_MASK and (mask & IMM12_MASK) == IMM12_MASK
        if not (std_i or cbo_i):
            errors.append(
                f"{loc}: '{entry.mnemonic}' (I) must either leave both rd[11:7] "
                f"and imm12[31:20] unmasked (standard I) or fix both (cbo.*); "
                f"mask=0x{mask:08X}"
            )
    elif fmt == "I_SHAMT6":
        require_unmasked(RD_MASK, "rd[11:7]")
        require_unmasked(RS1_MASK, "rs1[19:15]")
        require_unmasked(SHAMT6_MASK, "shamt[25:20]")
        require_fixed(FUNCT6_MASK, "funct6[31:26]")
    elif fmt == "I_SHAMT5":
        require_unmasked(RD_MASK, "rd[11:7]")
        require_unmasked(RS1_MASK, "rs1[19:15]")
        require_unmasked(RS2_MASK, "shamt[24:20]")
        require_fixed(FUNCT7_MASK, "funct7[31:25]")
    elif fmt in ("S", "B"):
        require_unmasked(RS1_MASK, "rs1[19:15]")
        require_unmasked(RS2_MASK, "rs2[24:20]")
        require_unmasked(FUNCT7_MASK, "imm[31:25]")
        require_unmasked(RD_MASK, "imm[11:7]")
    elif fmt in ("U", "J"):
        require_unmasked(RD_MASK, "rd[11:7]")
        require_unmasked(IMM20_MASK, "imm[31:12]")
    elif fmt == "AMO":
        require_unmasked(RD_MASK, "rd[11:7]")
        require_unmasked(RS1_MASK, "rs1[19:15]")
        require_unmasked(AQRL_MASK, "aq/rl[26:25]")
        require_all_or_nothing(RS2_MASK, "rs2[24:20]")
    elif fmt == "CSR":
        require_unmasked(RD_MASK, "rd[11:7]")
        require_unmasked(RS1_MASK, "rs1[19:15]")
        require_unmasked(IMM12_MASK, "csr[31:20]")
    elif fmt == "FENCE":
        require_unmasked(IMM12_MASK, "{fm,pred,succ}[31:20]")
    elif fmt == "RS1_RS2":
        require_unmasked(RS1_MASK, "rs1[19:15]")
        require_unmasked(RS2_MASK, "rs2[24:20]")
        require_fixed(RD_MASK, "rd[11:7]")
    elif fmt == "R_RM":
        require_unmasked(RD_MASK, "rd[11:7]")
        require_unmasked(RS1_MASK, "rs1[19:15]")
        require_unmasked(FUNCT3_MASK, "rm[14:12]")
        require_all_or_nothing(RS2_MASK, "rs2[24:20]")
    elif fmt == "R4":
        require_unmasked(RD_MASK, "rd[11:7]")
        require_unmasked(RS1_MASK, "rs1[19:15]")
        require_unmasked(RS2_MASK, "rs2[24:20]")
        require_unmasked(RS3_MASK, "rs3[31:27]")
        require_unmasked(FUNCT3_MASK, "rm[14:12]")
        require_fixed(AQRL_MASK, "fmt[26:25]")
    elif fmt == "NONE":
        # `NONE` allows either fully fixed system words (`ecall`) or wildcard
        # hint/reserved fields (`fence.i` per RV spec).
        pass

    return errors


def validate_entries(entries: list[IsaEntry]) -> None:
    """Validate all architectural, uniqueness, format, and disjointness rules."""
    errors: list[str] = []

    seen_mnemonics: dict[str, IsaEntry] = {}
    seen_opcodes: dict[str, IsaEntry] = {}
    seen_asm_names: dict[str, IsaEntry] = {}

    for entry in entries:
        loc = f"{entry.source_path}:{entry.line_no}"

        # Rule 3: 32-bit RISC-V major-opcode invariant matching `MajorOpBuckets`.
        if (entry.mask & OPCODE_MASK) != OPCODE_MASK:
            errors.append(
                f"{loc}: '{entry.mnemonic}' must fix major opcode bits [6:0] "
                f"(mask & 0x7F == 0x{entry.mask & OPCODE_MASK:02X}, expected 0x7F)"
            )
        if (entry.match & 0x3) != 0x3:
            errors.append(
                f"{loc}: '{entry.mnemonic}' low two opcode bits [1:0] must be "
                f"0b11 for 32-bit uncompressed RISC-V instructions "
                f"(got 0b{entry.match & 0x3:02b})"
            )

        # Rule 4: Unique mnemonic, derived `RvOpcode`, and PascalCase `test_asm` name.
        if entry.opcode_name == "ILLEGAL":
            errors.append(
                f"{loc}: '{entry.mnemonic}' collides with reserved RvOpcode::ILLEGAL"
            )

        if entry.mnemonic in seen_mnemonics:
            prev = seen_mnemonics[entry.mnemonic]
            errors.append(
                f"{loc}: duplicate mnemonic '{entry.mnemonic}' "
                f"(first defined at line {prev.line_no})"
            )
        else:
            seen_mnemonics[entry.mnemonic] = entry

        if entry.opcode_name in seen_opcodes:
            prev = seen_opcodes[entry.opcode_name]
            errors.append(
                f"{loc}: duplicate derived RvOpcode::{entry.opcode_name} for "
                f"'{entry.mnemonic}' (conflicts with '{prev.mnemonic}' at line {prev.line_no})"
            )
        else:
            seen_opcodes[entry.opcode_name] = entry

        if entry.asm_name in seen_asm_names:
            prev = seen_asm_names[entry.asm_name]
            errors.append(
                f"{loc}: duplicate derived test_asm identifier '{entry.asm_name}' "
                f"for '{entry.mnemonic}' (conflicts with '{prev.mnemonic}' at line {prev.line_no})"
            )
        else:
            seen_asm_names[entry.asm_name] = entry

        # Rule 5: Format-vs-mask operand consistency.
        errors.extend(_check_format_vs_mask(entry))

    # Rule 6: O(N^2) pairwise disjointness across ALL 32-bit encodings.
    num_entries = len(entries)
    for i in range(num_entries):
        a = entries[i]
        for j in range(i + 1, num_entries):
            b = entries[j]
            common = a.mask & b.mask
            if ((a.match ^ b.match) & common) == 0:
                # Because wildcard bits are 0 in `match` and common fixed bits
                # agree, `a.match | b.match` is a guaranteed concrete witness
                # matching both `a` and `b`.
                witness = a.match | b.match
                errors.append(
                    f"encoding overlap between '{a.mnemonic}' (line {a.line_no}) "
                    f"and '{b.mnemonic}' (line {b.line_no}): "
                    f"witness word 0x{witness:08X} matches both "
                    f"(mask_a=0x{a.mask:08X}, match_a=0x{a.match:08X}; "
                    f"mask_b=0x{b.mask:08X}, match_b=0x{b.match:08X})"
                )

    if errors:
        raise ValidationError("\n".join(errors))


# =============================================================================
# C++20 Header Rendering
# =============================================================================


def _generated_banner(title: str, extra_notes: list[str] | None = None) -> list[str]:
    """Build a uniform `// AUTO-GENERATED` file banner."""
    lines = [
        "#pragma once",
        "",
        "// =============================================================================",
        f"// {title}",
        "// =============================================================================",
        "// AUTO-GENERATED FILE — DO NOT EDIT.",
        "// Source:    src/frontend/rv64_isa.def",
        "// Generator: scripts/gen_decoder.py",
    ]
    if extra_notes:
        lines.append("//")
        for note in extra_notes:
            lines.append(f"// {note}")
    lines.append(
        "// ============================================================================="
    )
    return lines


def render_opcodes_header(entries: list[IsaEntry]) -> str:
    """Render `generated/frontend/rv64_opcodes_gen.hpp`."""
    total_opcodes = len(entries) + 1  # ILLEGAL = 0 + all defined ops
    lines = _generated_banner(
        "frontend/rv64_opcodes_gen.hpp — Generated RV64 Opcode Enum & Name Table",
        extra_notes=[
            "Included at global scope by `src/frontend/decoded_inst.hpp`.",
        ],
    )
    lines.extend(
        [
            "",
            "#include <array>",
            "#include <cstddef>",
            "#include <cstdint>",
            "#include <string_view>",
            "",
            "namespace prism {",
            "",
            "// Canonical decoded RV64 opcode set (`ILLEGAL = 0` plus all 32-bit",
            "// instructions declared in `src/frontend/rv64_isa.def`).",
            "enum class RvOpcode : uint16_t {",
            "  ILLEGAL = 0,",
        ]
    )

    for entry in entries:
        lines.append(f"  {entry.opcode_name},")

    lines.extend(
        [
            "};",
            "",
            f"inline constexpr std::size_t kRvOpcodeCount = {total_opcodes};",
            "",
            "inline constexpr std::array<std::string_view, kRvOpcodeCount> kRvOpcodeNames = {{",
            '    "illegal",',
        ]
    )

    for entry in entries:
        lines.append(f'    "{entry.mnemonic}",')

    lines.extend(
        [
            "}};",
            "",
            "// Returns the lowercase RISC-V mnemonic for `op`, or \"unknown\" if out of range.",
            "constexpr std::string_view RvOpcodeName(RvOpcode op) noexcept {",
            "  const auto idx = static_cast<std::size_t>(op);",
            '  return (idx < kRvOpcodeNames.size()) ? kRvOpcodeNames[idx] : std::string_view{"unknown"};',
            "}",
            "",
            "}  // namespace prism",
            "",
        ]
    )
    return "\n".join(lines)


def render_decode_table_header(entries: list[IsaEntry]) -> str:
    """Render `generated/frontend/rv64_decode_table_gen.hpp`."""
    lines = _generated_banner(
        "frontend/rv64_decode_table_gen.hpp — Generated 32-Bit RV64 Decode Table",
        extra_notes=[
            "Included at global scope by `src/frontend/decode_table.hpp` after",
            "`prism::InstFormat` and `prism::DecodeEntry` have been declared.",
        ],
    )
    lines.extend(
        [
            "",
            "#include <array>",
            "",
            "namespace prism {",
            "",
            f"inline constexpr std::array<DecodeEntry, {len(entries)}> kAllDecodeEntries = {{{{",
        ]
    )

    for entry in entries:
        lines.append(
            f"    {{0x{entry.mask:08X}U, 0x{entry.match:08X}U, "
            f"RvOpcode::{entry.opcode_name}, InstGroup::{entry.group}, "
            f"IsaExt::{entry.ext}, InstFormat::{entry.inst_format}}},"
        )

    lines.extend(
        [
            "}};",
            "",
            "}  // namespace prism",
            "",
        ]
    )
    return "\n".join(lines)


def _render_asm_function(entry: IsaEntry) -> list[str]:
    """Render one typed `constexpr uint32_t` encoder in `prism::test_asm`."""
    name = entry.asm_name
    match_hex = f"0x{entry.match:08X}U"
    fmt = entry.inst_format
    mask = entry.mask

    if fmt == "R":
        if (mask & RS2_MASK) == 0:
            return [
                f"constexpr uint32_t {name}(RegIdx rd, RegIdx rs1, RegIdx rs2) noexcept {{",
                f"  return detail::PackR({match_hex}, rd, rs1, rs2);",
                "}",
            ]
        return [
            f"constexpr uint32_t {name}(RegIdx rd, RegIdx rs1) noexcept {{",
            f"  return detail::PackRUnary({match_hex}, rd, rs1);",
            "}",
        ]

    if fmt == "I":
        if (mask & RD_MASK) == RD_MASK and (mask & IMM12_MASK) == IMM12_MASK:
            return [
                f"constexpr uint32_t {name}(RegIdx rs1) noexcept {{",
                f"  return detail::PackRs1Only({match_hex}, rs1);",
                "}",
            ]
        return [
            f"constexpr uint32_t {name}(RegIdx rd, RegIdx rs1, int32_t imm12) noexcept {{",
            f"  return detail::PackI({match_hex}, rd, rs1, imm12);",
            "}",
        ]

    if fmt == "I_SHAMT6":
        return [
            f"constexpr uint32_t {name}(RegIdx rd, RegIdx rs1, uint32_t shamt) noexcept {{",
            f"  return detail::PackIShamt6({match_hex}, rd, rs1, shamt);",
            "}",
        ]

    if fmt == "I_SHAMT5":
        return [
            f"constexpr uint32_t {name}(RegIdx rd, RegIdx rs1, uint32_t shamt) noexcept {{",
            f"  return detail::PackIShamt5({match_hex}, rd, rs1, shamt);",
            "}",
        ]

    if fmt == "S":
        return [
            f"constexpr uint32_t {name}(RegIdx rs2, RegIdx rs1, int32_t imm12) noexcept {{",
            f"  return detail::PackS({match_hex}, rs2, rs1, imm12);",
            "}",
        ]

    if fmt == "B":
        return [
            f"constexpr uint32_t {name}(RegIdx rs1, RegIdx rs2, int32_t offset) noexcept {{",
            f"  return detail::PackB({match_hex}, rs1, rs2, offset);",
            "}",
        ]

    if fmt == "U":
        return [
            f"constexpr uint32_t {name}(RegIdx rd, uint32_t imm20) noexcept {{",
            f"  return detail::PackU({match_hex}, rd, imm20);",
            "}",
        ]

    if fmt == "J":
        return [
            f"constexpr uint32_t {name}(RegIdx rd, int32_t offset) noexcept {{",
            f"  return detail::PackJ({match_hex}, rd, offset);",
            "}",
        ]

    if fmt == "AMO":
        if (mask & RS2_MASK) == RS2_MASK:
            return [
                f"constexpr uint32_t {name}(RegIdx rd, RegIdx rs1, bool aq = false, bool rl = false) noexcept {{",
                f"  return detail::PackLr({match_hex}, rd, rs1, aq, rl);",
                "}",
            ]
        return [
            f"constexpr uint32_t {name}(RegIdx rd, RegIdx rs1, RegIdx rs2, bool aq = false, bool rl = false) noexcept {{",
            f"  return detail::PackAmo({match_hex}, rd, rs1, rs2, aq, rl);",
            "}",
        ]

    if fmt == "CSR":
        return [
            f"constexpr uint32_t {name}(RegIdx rd, uint16_t csr, RegIdx rs1_or_zimm) noexcept {{",
            f"  return detail::PackCsr({match_hex}, rd, csr, rs1_or_zimm);",
            "}",
        ]

    if fmt == "FENCE":
        return [
            f"constexpr uint32_t {name}(uint32_t pred = 0xFU, uint32_t succ = 0xFU, uint32_t fm = 0U) noexcept {{",
            f"  return detail::PackFence({match_hex}, pred, succ, fm);",
            "}",
        ]

    if fmt == "RS1_RS2":
        return [
            f"constexpr uint32_t {name}(RegIdx rs1 = 0, RegIdx rs2 = 0) noexcept {{",
            f"  return detail::PackRs1Rs2({match_hex}, rs1, rs2);",
            "}",
        ]

    if fmt == "R_RM":
        if (mask & RS2_MASK) == 0:
            return [
                f"constexpr uint32_t {name}(RegIdx rd, RegIdx rs1, RegIdx rs2, uint32_t rm = 7U) noexcept {{",
                f"  return detail::PackRRm({match_hex}, rd, rs1, rs2, rm);",
                "}",
            ]
        return [
            f"constexpr uint32_t {name}(RegIdx rd, RegIdx rs1, uint32_t rm = 7U) noexcept {{",
            f"  return detail::PackRRmUnary({match_hex}, rd, rs1, rm);",
            "}",
        ]

    if fmt == "R4":
        return [
            f"constexpr uint32_t {name}(RegIdx rd, RegIdx rs1, RegIdx rs2, RegIdx rs3, uint32_t rm = 7U) noexcept {{",
            f"  return detail::PackR4({match_hex}, rd, rs1, rs2, rs3, rm);",
            "}",
        ]

    if fmt == "NONE":
        return [
            f"constexpr uint32_t {name}() noexcept {{",
            f"  return {match_hex};",
            "}",
        ]

    raise ValidationError(f"Unsupported InstFormat '{fmt}' for '{entry.mnemonic}'")


def render_asm_header(entries: list[IsaEntry]) -> str:
    """Render `generated/tests/rv64_asm_gen.hpp`."""
    lines = _generated_banner(
        "tests/rv64_asm_gen.hpp — Generated Typed RV64 Test Instruction Encoders",
        extra_notes=[
            "Included by `tests/common/rv64_asm.hpp`.",
            "All signed immediates are cast to `uint32_t` prior to bit masking and",
            "shifting so negative offsets remain free of signed-shift UB under UBSan.",
        ],
    )
    lines.extend(
        [
            "",
            "#include <cstdint>",
            "",
            '#include "core/types.hpp"',
            "",
            "namespace prism::test_asm {",
            "",
            "namespace detail {",
            "",
            "constexpr uint32_t PackR(uint32_t match, RegIdx rd, RegIdx rs1, RegIdx rs2) noexcept {",
            "  return match | ((static_cast<uint32_t>(rs2) & 0x1FU) << 20) |",
            "         ((static_cast<uint32_t>(rs1) & 0x1FU) << 15) |",
            "         ((static_cast<uint32_t>(rd) & 0x1FU) << 7);",
            "}",
            "",
            "constexpr uint32_t PackRUnary(uint32_t match, RegIdx rd, RegIdx rs1) noexcept {",
            "  return match | ((static_cast<uint32_t>(rs1) & 0x1FU) << 15) |",
            "         ((static_cast<uint32_t>(rd) & 0x1FU) << 7);",
            "}",
            "",
            "constexpr uint32_t PackI(uint32_t match, RegIdx rd, RegIdx rs1, int32_t imm12) noexcept {",
            "  return match | ((static_cast<uint32_t>(imm12) & 0xFFFU) << 20) |",
            "         ((static_cast<uint32_t>(rs1) & 0x1FU) << 15) |",
            "         ((static_cast<uint32_t>(rd) & 0x1FU) << 7);",
            "}",
            "",
            "constexpr uint32_t PackRs1Only(uint32_t match, RegIdx rs1) noexcept {",
            "  return match | ((static_cast<uint32_t>(rs1) & 0x1FU) << 15);",
            "}",
            "",
            "constexpr uint32_t PackIShamt6(uint32_t match, RegIdx rd, RegIdx rs1,",
            "                               uint32_t shamt) noexcept {",
            "  return match | ((shamt & 0x3FU) << 20) |",
            "         ((static_cast<uint32_t>(rs1) & 0x1FU) << 15) |",
            "         ((static_cast<uint32_t>(rd) & 0x1FU) << 7);",
            "}",
            "",
            "constexpr uint32_t PackIShamt5(uint32_t match, RegIdx rd, RegIdx rs1,",
            "                               uint32_t shamt) noexcept {",
            "  return match | ((shamt & 0x1FU) << 20) |",
            "         ((static_cast<uint32_t>(rs1) & 0x1FU) << 15) |",
            "         ((static_cast<uint32_t>(rd) & 0x1FU) << 7);",
            "}",
            "",
            "constexpr uint32_t PackS(uint32_t match, RegIdx rs2, RegIdx rs1, int32_t imm12) noexcept {",
            "  const uint32_t uimm = static_cast<uint32_t>(imm12);",
            "  return match | (((uimm >> 5) & 0x7FU) << 25) |",
            "         ((static_cast<uint32_t>(rs2) & 0x1FU) << 20) |",
            "         ((static_cast<uint32_t>(rs1) & 0x1FU) << 15) | ((uimm & 0x1FU) << 7);",
            "}",
            "",
            "constexpr uint32_t PackB(uint32_t match, RegIdx rs1, RegIdx rs2, int32_t offset) noexcept {",
            "  const uint32_t uimm = static_cast<uint32_t>(offset);",
            "  return match | (((uimm >> 12) & 0x1U) << 31) | (((uimm >> 5) & 0x3FU) << 25) |",
            "         ((static_cast<uint32_t>(rs2) & 0x1FU) << 20) |",
            "         ((static_cast<uint32_t>(rs1) & 0x1FU) << 15) |",
            "         (((uimm >> 1) & 0xFU) << 8) | (((uimm >> 11) & 0x1U) << 7);",
            "}",
            "",
            "constexpr uint32_t PackU(uint32_t match, RegIdx rd, uint32_t imm20) noexcept {",
            "  return match | ((imm20 & 0xFFFFFU) << 12) | ((static_cast<uint32_t>(rd) & 0x1FU) << 7);",
            "}",
            "",
            "constexpr uint32_t PackJ(uint32_t match, RegIdx rd, int32_t offset) noexcept {",
            "  const uint32_t uimm = static_cast<uint32_t>(offset);",
            "  return match | (((uimm >> 20) & 0x1U) << 31) | (((uimm >> 1) & 0x3FFU) << 21) |",
            "         (((uimm >> 11) & 0x1U) << 20) | (((uimm >> 12) & 0xFFU) << 12) |",
            "         ((static_cast<uint32_t>(rd) & 0x1FU) << 7);",
            "}",
            "",
            "constexpr uint32_t PackLr(uint32_t match, RegIdx rd, RegIdx rs1, bool aq,",
            "                          bool rl) noexcept {",
            "  return match | ((aq ? 1U : 0U) << 26) | ((rl ? 1U : 0U) << 25) |",
            "         ((static_cast<uint32_t>(rs1) & 0x1FU) << 15) |",
            "         ((static_cast<uint32_t>(rd) & 0x1FU) << 7);",
            "}",
            "",
            "constexpr uint32_t PackAmo(uint32_t match, RegIdx rd, RegIdx rs1, RegIdx rs2, bool aq,",
            "                           bool rl) noexcept {",
            "  return match | ((aq ? 1U : 0U) << 26) | ((rl ? 1U : 0U) << 25) |",
            "         ((static_cast<uint32_t>(rs2) & 0x1FU) << 20) |",
            "         ((static_cast<uint32_t>(rs1) & 0x1FU) << 15) |",
            "         ((static_cast<uint32_t>(rd) & 0x1FU) << 7);",
            "}",
            "",
            "constexpr uint32_t PackCsr(uint32_t match, RegIdx rd, uint16_t csr,",
            "                           RegIdx rs1_or_zimm) noexcept {",
            "  return match | ((static_cast<uint32_t>(csr) & 0xFFFU) << 20) |",
            "         ((static_cast<uint32_t>(rs1_or_zimm) & 0x1FU) << 15) |",
            "         ((static_cast<uint32_t>(rd) & 0x1FU) << 7);",
            "}",
            "",
            "constexpr uint32_t PackFence(uint32_t match, uint32_t pred, uint32_t succ,",
            "                             uint32_t fm) noexcept {",
            "  return match | ((fm & 0xFU) << 28) | ((pred & 0xFU) << 24) | ((succ & 0xFU) << 20);",
            "}",
            "",
            "constexpr uint32_t PackRs1Rs2(uint32_t match, RegIdx rs1, RegIdx rs2) noexcept {",
            "  return match | ((static_cast<uint32_t>(rs2) & 0x1FU) << 20) |",
            "         ((static_cast<uint32_t>(rs1) & 0x1FU) << 15);",
            "}",
            "",
            "constexpr uint32_t PackRRm(uint32_t match, RegIdx rd, RegIdx rs1, RegIdx rs2,",
            "                           uint32_t rm) noexcept {",
            "  return match | ((static_cast<uint32_t>(rs2) & 0x1FU) << 20) |",
            "         ((static_cast<uint32_t>(rs1) & 0x1FU) << 15) | ((rm & 0x7U) << 12) |",
            "         ((static_cast<uint32_t>(rd) & 0x1FU) << 7);",
            "}",
            "",
            "constexpr uint32_t PackRRmUnary(uint32_t match, RegIdx rd, RegIdx rs1,",
            "                                uint32_t rm) noexcept {",
            "  return match | ((static_cast<uint32_t>(rs1) & 0x1FU) << 15) | ((rm & 0x7U) << 12) |",
            "         ((static_cast<uint32_t>(rd) & 0x1FU) << 7);",
            "}",
            "",
            "constexpr uint32_t PackR4(uint32_t match, RegIdx rd, RegIdx rs1, RegIdx rs2, RegIdx rs3,",
            "                          uint32_t rm) noexcept {",
            "  return match | ((static_cast<uint32_t>(rs3) & 0x1FU) << 27) |",
            "         ((static_cast<uint32_t>(rs2) & 0x1FU) << 20) |",
            "         ((static_cast<uint32_t>(rs1) & 0x1FU) << 15) | ((rm & 0x7U) << 12) |",
            "         ((static_cast<uint32_t>(rd) & 0x1FU) << 7);",
            "}",
            "",
            "}  // namespace detail",
            "",
        ]
    )

    for entry in entries:
        lines.extend(_render_asm_function(entry))
        lines.append("")

    lines.append("}  // namespace prism::test_asm")
    lines.append("")
    return "\n".join(lines)


# =============================================================================
# Conditional Atomic File Writer
# =============================================================================


def write_if_changed(path: Path, content: str) -> bool:
    """Write `content` to `path` atomically ONLY if content differs.

    Creates missing parent directories automatically. Preserves mtime when
    existing file bytes already match `content` so Ninja skips redundant
    recompilations after comment-only edits.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        try:
            if path.read_text(encoding="utf-8") == content:
                return False
        except OSError:
            pass

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            tmp_file.write(content)
        os.replace(tmp_path, path)
        tmp_path = None
        return True
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


# =============================================================================
# CLI Entrypoint
# =============================================================================


def parse_args(argv: list[str]) -> argparse.Namespace:
    """Parse command-line options."""
    parser = argparse.ArgumentParser(
        description=(
            "Validate src/frontend/rv64_isa.def and generate RV64 opcode, "
            "decode table, and typed test assembler C++20 headers."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to declarative ISA definition file (e.g., src/frontend/rv64_isa.def).",
    )
    parser.add_argument(
        "--out-opcodes",
        type=Path,
        default=None,
        help="Output path for generated frontend/rv64_opcodes_gen.hpp.",
    )
    parser.add_argument(
        "--out-table",
        type=Path,
        default=None,
        help="Output path for generated frontend/rv64_decode_table_gen.hpp.",
    )
    parser.add_argument(
        "--out-asm",
        type=Path,
        default=None,
        help="Output path for generated tests/rv64_asm_gen.hpp.",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate --input without writing any output headers.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Parse, validate, and optionally generate RV64 ISA C++ headers."""
    args = parse_args(sys.argv[1:] if argv is None else argv)

    if not args.input.is_file():
        print(
            f"error: --input '{args.input}' does not exist or is not a file",
            file=sys.stderr,
        )
        return 2

    if not args.validate_only and not (
        args.out_opcodes or args.out_table or args.out_asm
    ):
        print(
            "error: specify at least one of --out-opcodes, --out-table, --out-asm, "
            "or pass --validate-only",
            file=sys.stderr,
        )
        return 2

    try:
        entries = parse_isa_def(args.input)
        validate_entries(entries)
    except ValidationError as exc:
        print(f"ISA validation failed:\n{exc}", file=sys.stderr)
        return 1

    if args.validate_only:
        print(
            f"ISA table OK: {len(entries)} 32-bit instructions validated "
            f"({args.input})."
        )
        return 0

    if args.out_opcodes is not None:
        write_if_changed(args.out_opcodes, render_opcodes_header(entries))

    if args.out_table is not None:
        write_if_changed(args.out_table, render_decode_table_header(entries))

    if args.out_asm is not None:
        write_if_changed(args.out_asm, render_asm_header(entries))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
