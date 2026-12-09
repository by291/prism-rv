#!/usr/bin/env python3
"""Generate RV64 opcode, decode table, and typed test assembler headers.

Reads `src/frontend/rv64_isa.def`, validates architectural bit-field and
O(N^2) pairwise disjointness invariants, and atomically writes (only on diff):
  1. `frontend/rv64_opcodes_gen.hpp`      — `RvOpcode`, `kRvOpcodeNames`, `RvOpcodeName`
  2. `frontend/rv64_decode_table_gen.hpp` — `kAllDecodeEntries`
  3. `tests/rv64_asm_gen.hpp`             — typed `constexpr uint32_t` test encoders

Static `detail::Pack*` bit-packing helpers live in `tests/common/rv64_asm.hpp`
(included right before `tests/rv64_asm_gen.hpp`). Python 3 stdlib only.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

VALID_GROUPS = frozenset({"RVI", "RVM", "RVA", "RVB", "RVF", "RVD", "ZICSR", "PRIV"})

VALID_EXTS = frozenset(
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

VALID_FORMATS = frozenset(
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
RD_MASK = 0x00000F80  # [11:7]
FUNCT3_MASK = 0x00007000  # [14:12] (also FP rounding mode `rm`)
RS1_MASK = 0x000F8000  # [19:15]
RS2_MASK = 0x01F00000  # [24:20] (also 5-bit `shamt`)
SHAMT6_MASK = 0x03F00000  # [25:20]
AQRL_MASK = 0x06000000  # [26:25] (also R4 FP `fmt`)
FUNCT7_MASK = 0xFE000000  # [31:25]
FUNCT6_MASK = 0xFC000000  # [31:26]
IMM12_MASK = 0xFFF00000  # [31:20] (I-imm, CSR addr, FENCE {fm,pred,succ})
IMM20_MASK = 0xFFFFF000  # [31:12] (U-imm, J-imm)
RS3_MASK = 0xF8000000  # [31:27]

_MNEMONIC_RE = re.compile(r"^[a-z][a-z0-9]*(?:\.[a-z0-9]+)*$")

# Declarative format-vs-mask constraints: format -> (unmasked, fixed, all_or_nothing).
# Format "I" also enforces the standard-I vs. CBO (`cbo.*`) dual rule separately;
# "NONE" allows both fully fixed words (`ecall`) and wildcard hint bits (`fence.i`).
_Field = tuple[int, str]
_FORMAT_RULES: dict[
    str, tuple[tuple[_Field, ...], tuple[_Field, ...], tuple[_Field, ...]]
] = {
    "R": (
        ((RD_MASK, "rd[11:7]"), (RS1_MASK, "rs1[19:15]")),
        (),
        ((RS2_MASK, "rs2[24:20]"),),
    ),
    "I": (((RS1_MASK, "rs1[19:15]"),), (), ()),
    "I_SHAMT6": (
        (
            (RD_MASK, "rd[11:7]"),
            (RS1_MASK, "rs1[19:15]"),
            (SHAMT6_MASK, "shamt[25:20]"),
        ),
        ((FUNCT6_MASK, "funct6[31:26]"),),
        (),
    ),
    "I_SHAMT5": (
        ((RD_MASK, "rd[11:7]"), (RS1_MASK, "rs1[19:15]"), (RS2_MASK, "shamt[24:20]")),
        ((FUNCT7_MASK, "funct7[31:25]"),),
        (),
    ),
    "S": (
        (
            (RS1_MASK, "rs1[19:15]"),
            (RS2_MASK, "rs2[24:20]"),
            (FUNCT7_MASK, "imm[31:25]"),
            (RD_MASK, "imm[11:7]"),
        ),
        (),
        (),
    ),
    "B": (
        (
            (RS1_MASK, "rs1[19:15]"),
            (RS2_MASK, "rs2[24:20]"),
            (FUNCT7_MASK, "imm[31:25]"),
            (RD_MASK, "imm[11:7]"),
        ),
        (),
        (),
    ),
    "U": (((RD_MASK, "rd[11:7]"), (IMM20_MASK, "imm[31:12]")), (), ()),
    "J": (((RD_MASK, "rd[11:7]"), (IMM20_MASK, "imm[31:12]")), (), ()),
    "AMO": (
        ((RD_MASK, "rd[11:7]"), (RS1_MASK, "rs1[19:15]"), (AQRL_MASK, "aq/rl[26:25]")),
        (),
        ((RS2_MASK, "rs2[24:20]"),),
    ),
    "CSR": (
        ((RD_MASK, "rd[11:7]"), (RS1_MASK, "rs1[19:15]"), (IMM12_MASK, "csr[31:20]")),
        (),
        (),
    ),
    "FENCE": (((IMM12_MASK, "{fm,pred,succ}[31:20]"),), (), ()),
    "RS1_RS2": (
        ((RS1_MASK, "rs1[19:15]"), (RS2_MASK, "rs2[24:20]")),
        ((RD_MASK, "rd[11:7]"),),
        (),
    ),
    "R_RM": (
        ((RD_MASK, "rd[11:7]"), (RS1_MASK, "rs1[19:15]"), (FUNCT3_MASK, "rm[14:12]")),
        (),
        ((RS2_MASK, "rs2[24:20]"),),
    ),
    "R4": (
        (
            (RD_MASK, "rd[11:7]"),
            (RS1_MASK, "rs1[19:15]"),
            (RS2_MASK, "rs2[24:20]"),
            (RS3_MASK, "rs3[31:27]"),
            (FUNCT3_MASK, "rm[14:12]"),
        ),
        ((AQRL_MASK, "fmt[26:25]"),),
        (),
    ),
    "NONE": ((), (), ()),
}

# Typed `prism::test_asm` encoder templates: (format, variant) -> (params, body_expr).
_ASM_SPECS: dict[tuple[str, str], tuple[str, str]] = {
    ("R", "binary"): (
        "RegIdx rd, RegIdx rs1, RegIdx rs2",
        "detail::PackR({m}, rd, rs1, rs2)",
    ),
    ("R", "unary"): ("RegIdx rd, RegIdx rs1", "detail::PackRUnary({m}, rd, rs1)"),
    ("I", "std"): (
        "RegIdx rd, RegIdx rs1, int32_t imm12",
        "detail::PackI({m}, rd, rs1, imm12)",
    ),
    ("I", "cbo"): ("RegIdx rs1", "detail::PackRs1Only({m}, rs1)"),
    ("I_SHAMT6", ""): (
        "RegIdx rd, RegIdx rs1, uint32_t shamt",
        "detail::PackIShamt6({m}, rd, rs1, shamt)",
    ),
    ("I_SHAMT5", ""): (
        "RegIdx rd, RegIdx rs1, uint32_t shamt",
        "detail::PackIShamt5({m}, rd, rs1, shamt)",
    ),
    ("S", ""): (
        "RegIdx rs2, RegIdx rs1, int32_t imm12",
        "detail::PackS({m}, rs2, rs1, imm12)",
    ),
    ("B", ""): (
        "RegIdx rs1, RegIdx rs2, int32_t offset",
        "detail::PackB({m}, rs1, rs2, offset)",
    ),
    ("U", ""): ("RegIdx rd, uint32_t imm20", "detail::PackU({m}, rd, imm20)"),
    ("J", ""): ("RegIdx rd, int32_t offset", "detail::PackJ({m}, rd, offset)"),
    ("AMO", "lr"): (
        "RegIdx rd, RegIdx rs1, bool aq = false, bool rl = false",
        "detail::PackLr({m}, rd, rs1, aq, rl)",
    ),
    ("AMO", "amo"): (
        "RegIdx rd, RegIdx rs1, RegIdx rs2, bool aq = false, bool rl = false",
        "detail::PackAmo({m}, rd, rs1, rs2, aq, rl)",
    ),
    ("CSR", ""): (
        "RegIdx rd, uint16_t csr, RegIdx rs1_or_zimm",
        "detail::PackCsr({m}, rd, csr, rs1_or_zimm)",
    ),
    ("FENCE", ""): (
        "uint32_t pred = 0xFU, uint32_t succ = 0xFU, uint32_t fm = 0U",
        "detail::PackFence({m}, pred, succ, fm)",
    ),
    ("RS1_RS2", ""): (
        "RegIdx rs1 = 0, RegIdx rs2 = 0",
        "detail::PackRs1Rs2({m}, rs1, rs2)",
    ),
    ("R_RM", "binary"): (
        "RegIdx rd, RegIdx rs1, RegIdx rs2, uint32_t rm = 7U",
        "detail::PackRRm({m}, rd, rs1, rs2, rm)",
    ),
    ("R_RM", "unary"): (
        "RegIdx rd, RegIdx rs1, uint32_t rm = 7U",
        "detail::PackRRmUnary({m}, rd, rs1, rm)",
    ),
    ("R4", ""): (
        "RegIdx rd, RegIdx rs1, RegIdx rs2, RegIdx rs3, uint32_t rm = 7U",
        "detail::PackR4({m}, rd, rs1, rs2, rs3, rm)",
    ),
    ("NONE", ""): ("", "{m}"),
}


class ValidationError(Exception):
    """Raised when `.def` syntax or semantic invariants fail."""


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
    return mnemonic.upper().replace(".", "_")


def derive_asm_name(mnemonic: str) -> str:
    return "".join(part.capitalize() for part in mnemonic.split("."))


def parse_bit_pattern(raw_pattern: str, loc: str, mnemonic: str) -> tuple[int, int]:
    """Parse a 32-bit MSB-to-LSB bit pattern (`0`, `1`, `.`, optional `_`)."""
    stripped = raw_pattern.replace("_", "")
    if len(stripped) != 32:
        raise ValidationError(
            f"{loc}: '{mnemonic}' pattern '{raw_pattern}' has {len(stripped)} bits "
            f"(expected exactly 32 bits after stripping '_')"
        )

    mask = 0
    match = 0
    for idx, ch in enumerate(stripped):
        bit = 31 - idx
        if ch == "0":
            mask |= 1 << bit
        elif ch == "1":
            mask |= 1 << bit
            match |= 1 << bit
        elif ch != ".":
            raise ValidationError(
                f"{loc}: '{mnemonic}' pattern '{raw_pattern}' contains invalid "
                f"character '{ch}' at bit {bit} (allowed: '0', '1', '.', '_')"
            )
    return mask, match


def parse_isa_def(path: Path) -> list[IsaEntry]:
    """Parse all instruction records from `path`, aggregating all parse errors."""
    source_label = str(path)
    entries: list[IsaEntry] = []
    errors: list[str] = []

    for line_no, raw_line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), 1
    ):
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
                f"{loc}: invalid mnemonic '{mnemonic}' (must match ^[a-z][a-z0-9.]*$)"
            )
            continue

        for label, value, allowed in (
            ("InstGroup", group, VALID_GROUPS),
            ("IsaExt", ext, VALID_EXTS),
            ("InstFormat", inst_format, VALID_FORMATS),
        ):
            if value not in allowed:
                errors.append(
                    f"{loc}: '{mnemonic}' uses unknown {label} '{value}' "
                    f"(valid: {', '.join(sorted(allowed))})"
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


def _check_format_vs_mask(entry: IsaEntry) -> list[str]:
    """Verify an entry's bitmask matches its declared `InstFormat`."""
    errors: list[str] = []
    loc = f"{entry.source_path}:{entry.line_no}"
    fmt, mask = entry.inst_format, entry.mask
    unmasked, fixed, all_or_nothing = _FORMAT_RULES[fmt]

    for field_mask, name in unmasked:
        if (mask & field_mask) != 0:
            errors.append(
                f"{loc}: '{entry.mnemonic}' ({fmt}) fixes bits inside variable "
                f"field {name} (mask=0x{mask:08X}, field=0x{field_mask:08X})"
            )

    for field_mask, name in fixed:
        if (mask & field_mask) != field_mask:
            errors.append(
                f"{loc}: '{entry.mnemonic}' ({fmt}) leaves bits unfixed inside "
                f"required fixed field {name} (mask=0x{mask:08X}, field=0x{field_mask:08X})"
            )

    for field_mask, name in all_or_nothing:
        masked = mask & field_mask
        if masked not in (0, field_mask):
            errors.append(
                f"{loc}: '{entry.mnemonic}' ({fmt}) partially fixes {name} "
                f"(must be completely unmasked or completely fixed; "
                f"mask=0x{mask:08X}, field=0x{field_mask:08X})"
            )

    if fmt == "I":
        std_i = (mask & RD_MASK) == 0 and (mask & IMM12_MASK) == 0
        cbo_i = (mask & RD_MASK) == RD_MASK and (mask & IMM12_MASK) == IMM12_MASK
        if not (std_i or cbo_i):
            errors.append(
                f"{loc}: '{entry.mnemonic}' (I) must either leave both rd[11:7] "
                f"and imm12[31:20] unmasked (standard I) or fix both (cbo.*); "
                f"mask=0x{mask:08X}"
            )

    return errors


def validate_entries(entries: list[IsaEntry]) -> None:
    """Validate major-opcode, uniqueness, format-vs-mask, and disjointness rules."""
    errors: list[str] = []
    seen_mnemonics: dict[str, IsaEntry] = {}
    seen_opcodes: dict[str, IsaEntry] = {}
    seen_asm_names: dict[str, IsaEntry] = {}

    for entry in entries:
        loc = f"{entry.source_path}:{entry.line_no}"

        # 32-bit uncompressed RISC-V encodings must fix major opcode [6:0] with [1:0]=11.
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

        if entry.opcode_name == "ILLEGAL":
            errors.append(
                f"{loc}: '{entry.mnemonic}' collides with reserved RvOpcode::ILLEGAL"
            )

        for kind, key, table in (
            ("mnemonic", entry.mnemonic, seen_mnemonics),
            ("derived RvOpcode", entry.opcode_name, seen_opcodes),
            ("derived test_asm identifier", entry.asm_name, seen_asm_names),
        ):
            if key in table:
                prev = table[key]
                errors.append(
                    f"{loc}: duplicate {kind} '{key}' for '{entry.mnemonic}' "
                    f"(conflicts with '{prev.mnemonic}' at line {prev.line_no})"
                )
            else:
                table[key] = entry

        errors.extend(_check_format_vs_mask(entry))

    # O(N^2) pairwise disjointness: `a.match | b.match` is a guaranteed concrete
    # witness whenever two entries agree on all shared fixed bits.
    for i, a in enumerate(entries):
        for b in entries[i + 1 :]:
            if ((a.match ^ b.match) & (a.mask & b.mask)) == 0:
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


def _banner(title: str, note: str) -> list[str]:
    return [
        "#pragma once",
        "",
        "// =============================================================================",
        f"// {title}",
        "// =============================================================================",
        "// AUTO-GENERATED FILE — DO NOT EDIT.",
        "// Source:    src/frontend/rv64_isa.def",
        "// Generator: scripts/gen_decoder.py",
        "//",
        f"// {note}",
        "// =============================================================================",
    ]


def render_opcodes_header(entries: list[IsaEntry]) -> str:
    """Render `generated/frontend/rv64_opcodes_gen.hpp`."""
    lines = _banner(
        "frontend/rv64_opcodes_gen.hpp — Generated RV64 Opcode Enum & Name Table",
        "Included at global scope by `src/frontend/decoded_inst.hpp`.",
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
            "enum class RvOpcode : uint16_t {",
            "  ILLEGAL = 0,",
            *(f"  {e.opcode_name}," for e in entries),
            "};",
            "",
            f"inline constexpr std::size_t kRvOpcodeCount = {len(entries) + 1};",
            "",
            "inline constexpr std::array<std::string_view, kRvOpcodeCount> kRvOpcodeNames = {{",
            '    "illegal",',
            *(f'    "{e.mnemonic}",' for e in entries),
            "}};",
            "",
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
    lines = _banner(
        "frontend/rv64_decode_table_gen.hpp — Generated 32-Bit RV64 Decode Table",
        "Included by `src/frontend/decode_table.hpp` after `DecodeEntry` is declared.",
    )
    lines.extend(
        [
            "",
            "#include <array>",
            "",
            "namespace prism {",
            "",
            f"inline constexpr std::array<DecodeEntry, {len(entries)}> kAllDecodeEntries = {{{{",
            *(
                f"    {{0x{e.mask:08X}U, 0x{e.match:08X}U, RvOpcode::{e.opcode_name}, "
                f"InstGroup::{e.group}, IsaExt::{e.ext}, InstFormat::{e.inst_format}}},"
                for e in entries
            ),
            "}};",
            "",
            "}  // namespace prism",
            "",
        ]
    )
    return "\n".join(lines)


def _asm_variant(entry: IsaEntry) -> str:
    """Select the sub-variant for formats whose mask fixes optional operands."""
    fmt, mask = entry.inst_format, entry.mask
    if fmt in ("R", "R_RM"):
        return "binary" if (mask & RS2_MASK) == 0 else "unary"
    if fmt == "I":
        return (
            "cbo"
            if (mask & RD_MASK) == RD_MASK and (mask & IMM12_MASK) == IMM12_MASK
            else "std"
        )
    if fmt == "AMO":
        return "lr" if (mask & RS2_MASK) == RS2_MASK else "amo"
    return ""


def render_asm_header(entries: list[IsaEntry]) -> str:
    """Render `generated/tests/rv64_asm_gen.hpp`."""
    lines = _banner(
        "tests/rv64_asm_gen.hpp — Generated Typed RV64 Test Instruction Encoders",
        "Included by `tests/common/rv64_asm.hpp` after `detail::Pack*` helpers.",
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
        ]
    )

    for entry in entries:
        key = (entry.inst_format, _asm_variant(entry))
        if key not in _ASM_SPECS:
            raise ValidationError(
                f"Unsupported InstFormat '{entry.inst_format}' for '{entry.mnemonic}'"
            )
        params, expr_tmpl = _ASM_SPECS[key]
        body = expr_tmpl.format(m=f"0x{entry.match:08X}U")
        lines.extend(
            [
                f"constexpr uint32_t {entry.asm_name}({params}) noexcept {{",
                f"  return {body};",
                "}",
                "",
            ]
        )

    lines.extend(["}  // namespace prism::test_asm", ""])
    return "\n".join(lines)


def write_if_changed(path: Path, content: str) -> bool:
    """Write `content` atomically only on diff so Ninja skips redundant builds."""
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
        ) as tmp:
            tmp_path = Path(tmp.name)
            tmp.write(content)
        os.replace(tmp_path, path)
        tmp_path = None
        return True
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate rv64_isa.def and generate RV64 C++20 headers."
    )
    parser.add_argument(
        "--input", type=Path, required=True, help="Path to rv64_isa.def."
    )
    parser.add_argument(
        "--out-opcodes", type=Path, help="Output path for rv64_opcodes_gen.hpp."
    )
    parser.add_argument(
        "--out-table", type=Path, help="Output path for rv64_decode_table_gen.hpp."
    )
    parser.add_argument(
        "--out-asm", type=Path, help="Output path for rv64_asm_gen.hpp."
    )
    parser.add_argument(
        "--validate-only", action="store_true", help="Validate without writing."
    )
    args = parser.parse_args(argv)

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
            "error: specify at least one of --out-opcodes, --out-table, --out-asm, or --validate-only",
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
            f"ISA table OK: {len(entries)} 32-bit instructions validated ({args.input})."
        )
        return 0

    for out_path, renderer in (
        (args.out_opcodes, render_opcodes_header),
        (args.out_table, render_decode_table_header),
        (args.out_asm, render_asm_header),
    ):
        if out_path is not None:
            write_if_changed(out_path, renderer(entries))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
