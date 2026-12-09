"""Unit tests for `scripts/gen_decoder.py` and `src/frontend/rv64_isa.def`.

Covers:
1. Full parsing and validation of the live `src/frontend/rv64_isa.def` (209 ops).
2. Self-contained structural invariants on `rv64_isa.def`: total count, exact
   per-`InstGroup` and per-`IsaExt` counts, and representative known encodings.
3. O(N^2) pairwise overlap detection with mnemonic, line number, and concrete
   witness-word verification.
4. Rejection of malformed syntax, bit-pattern errors, major-opcode violations,
   duplicate identifiers, unknown enums, and format-vs-mask mismatches across
   all 15 `InstFormat` variants.
5. Conditional atomic write idempotency (`write_if_changed`) preserving file
   timestamps across unchanged re-runs.
6. Rendered C++20 output verification across opcodes, decode table, and typed
   test assembler headers.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import time
import unittest
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
ISA_DEF_PATH = REPO_ROOT / "src" / "frontend" / "rv64_isa.def"
GEN_SCRIPT_PATH = SCRIPTS_DIR / "gen_decoder.py"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import gen_decoder


def _write_temp_def(tmpdir: Path, content: str, name: str = "test.def") -> Path:
    path = tmpdir / name
    path.write_text(content, encoding="utf-8")
    return path


class TestLiveIsaDef(unittest.TestCase):
    """Validate `src/frontend/rv64_isa.def` end-to-end."""

    def test_live_def_parses_and_validates_209_entries(self) -> None:
        entries = gen_decoder.parse_isa_def(ISA_DEF_PATH)
        self.assertEqual(len(entries), 209)
        gen_decoder.validate_entries(entries)

    def test_cli_validate_only_succeeds(self) -> None:
        result = subprocess.run(
            [
                sys.executable,
                str(GEN_SCRIPT_PATH),
                "--input",
                str(ISA_DEF_PATH),
                "--validate-only",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr)

    def test_live_def_structural_invariants_and_known_encodings(self) -> None:
        """Verify exact group/ext counts and representative encodings in `rv64_isa.def`."""
        entries = gen_decoder.parse_isa_def(ISA_DEF_PATH)
        gen_decoder.validate_entries(entries)

        self.assertEqual(len(entries), 209)

        group_counts = Counter(e.group for e in entries)
        self.assertEqual(
            dict(group_counts),
            {
                "RVI": 52,
                "RVM": 13,
                "RVA": 22,
                "RVF": 30,
                "RVD": 32,
                "ZICSR": 6,
                "PRIV": 11,
                "RVB": 43,
            },
        )
        self.assertEqual(sum(group_counts.values()), 209)

        ext_counts = Counter(e.ext for e in entries)
        self.assertEqual(
            dict(ext_counts),
            {
                "I": 56,
                "ZICOND": 2,
                "M": 13,
                "A": 22,
                "F": 30,
                "D": 32,
                "ZICSR": 6,
                "ZIFENCEI": 1,
                "ZICBOM": 3,
                "ZICBOZ": 1,
                "ZBA": 8,
                "ZBB": 24,
                "ZBC": 3,
                "ZBS": 8,
            },
        )
        self.assertEqual(sum(ext_counts.values()), 209)

        # Spot-check representative encodings spanning every extension group.
        by_mnemonic = {e.mnemonic: e for e in entries}
        expected_encodings = {
            "lui": (0x0000007F, 0x00000037, "LUI", "RVI", "I", "U"),
            "add": (0xFE00707F, 0x00000033, "ADD", "RVI", "I", "R"),
            "lr.w": (0xF9F0707F, 0x1000202F, "LR_W", "RVA", "A", "AMO"),
            "fadd.s": (0xFE00007F, 0x00000053, "FADD_S", "RVF", "F", "R_RM"),
            "fmadd.d": (0x0600007F, 0x02000043, "FMADD_D", "RVD", "D", "R4"),
            "csrrw": (0x0000707F, 0x00001073, "CSRRW", "ZICSR", "ZICSR", "CSR"),
            "cbo.zero": (0xFFF07FFF, 0x0040200F, "CBO_ZERO", "PRIV", "ZICBOZ", "I"),
            "sfence.vma": (
                0xFE007FFF,
                0x12000073,
                "SFENCE_VMA",
                "PRIV",
                "I",
                "RS1_RS2",
            ),
            "zext.h": (0xFFF0707F, 0x0800403B, "ZEXT_H", "RVB", "ZBB", "R"),
            "rev8": (0xFFF0707F, 0x6B805013, "REV8", "RVB", "ZBB", "R"),
            "czero.eqz": (0xFE00707F, 0x0E005033, "CZERO_EQZ", "RVI", "ZICOND", "R"),
        }
        for mnemonic, expected in expected_encodings.items():
            self.assertIn(mnemonic, by_mnemonic)
            e = by_mnemonic[mnemonic]
            actual = (e.mask, e.match, e.opcode_name, e.group, e.ext, e.inst_format)
            self.assertEqual(
                actual, expected, msg=f"Unexpected encoding for '{mnemonic}'"
            )


class TestOverlapDetection(unittest.TestCase):
    """Verify O(N^2) pairwise overlap detection and witness reporting."""

    def test_overlapping_patterns_rejected_with_witness_word(self) -> None:
        content = """\
# Line 1
foo  0000000_....._....._000_....._0110011  RVI  I  R
bar  000000._....._....._000_....._0110011  RVI  I  R
"""
        with tempfile.TemporaryDirectory() as tmp:
            def_path = _write_temp_def(Path(tmp), content)
            entries = gen_decoder.parse_isa_def(def_path)
            with self.assertRaises(gen_decoder.ValidationError) as ctx:
                gen_decoder.validate_entries(entries)

            msg = str(ctx.exception)
            self.assertIn("foo", msg)
            self.assertIn("bar", msg)
            self.assertIn("line 2", msg)
            self.assertIn("line 3", msg)

            witness_match = re.search(r"0x([0-9A-Fa-f]{8})", msg)
            self.assertIsNotNone(
                witness_match, f"Expected 32-bit hex witness in: {msg}"
            )
            witness = int(witness_match.group(1), 16)
            self.assertEqual(witness & entries[0].mask, entries[0].match)
            self.assertEqual(witness & entries[1].mask, entries[1].match)

            # CLI must also exit non-zero and print diagnostics to stderr.
            proc = subprocess.run(
                [
                    sys.executable,
                    str(GEN_SCRIPT_PATH),
                    "--input",
                    str(def_path),
                    "--validate-only",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("foo", proc.stderr)
            self.assertIn("bar", proc.stderr)


class TestMalformedInputs(unittest.TestCase):
    """Verify every validation rule rejects malformed `.def` inputs."""

    def _assert_invalid(self, content: str, expected_substring: str) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            def_path = _write_temp_def(Path(tmp), content)
            with self.assertRaises(gen_decoder.ValidationError) as ctx:
                entries = gen_decoder.parse_isa_def(def_path)
                gen_decoder.validate_entries(entries)
            self.assertIn(
                expected_substring.lower(),
                str(ctx.exception).lower(),
                msg=f"Error message did not mention '{expected_substring}': {ctx.exception}",
            )

    def test_wrong_token_count_too_few(self) -> None:
        self._assert_invalid(
            "add 0000000_....._....._000_....._0110011 RVI I\n",
            "5 fields",
        )

    def test_wrong_token_count_too_many(self) -> None:
        self._assert_invalid(
            "add 0000000_....._....._000_....._0110011 RVI I R EXTRA\n",
            "5 fields",
        )

    def test_invalid_mnemonic_characters(self) -> None:
        self._assert_invalid(
            "ADD 0000000_....._....._000_....._0110011 RVI I R\n",
            "mnemonic",
        )
        self._assert_invalid(
            "add_w 0000000_....._....._000_....._0110011 RVI I R\n",
            "mnemonic",
        )

    def test_pattern_length_31_and_33(self) -> None:
        self._assert_invalid(
            "add 000000_....._....._000_....._0110011 RVI I R\n",
            "32 bits",
        )
        self._assert_invalid(
            "add 00000000_....._....._000_....._0110011 RVI I R\n",
            "32 bits",
        )

    def test_invalid_pattern_char(self) -> None:
        self._assert_invalid(
            "add 000000x_....._....._000_....._0110011 RVI I R\n",
            "invalid character",
        )

    def test_unfixed_major_opcode(self) -> None:
        self._assert_invalid(
            "add 0000000_....._....._000_....._.110011 RVI I R\n",
            "opcode",
        )

    def test_low_bits_not_11(self) -> None:
        self._assert_invalid(
            "add 0000000_....._....._000_....._0110010 RVI I R\n",
            "0b11",
        )

    def test_duplicate_mnemonic(self) -> None:
        self._assert_invalid(
            "add 0000000_....._....._000_....._0110011 RVI I R\n"
            "add 0100000_....._....._000_....._0110011 RVI I R\n",
            "duplicate",
        )

    def test_duplicate_pascal_case_asm_name(self) -> None:
        self._assert_invalid(
            "foo.0 0000000_....._....._000_....._0110011 RVI I R\n"
            "foo0  0100000_....._....._000_....._0110011 RVI I R\n",
            "Foo0",
        )

    def test_reserved_illegal_mnemonic_and_duplicate_opcode(self) -> None:
        self._assert_invalid(
            "illegal 0000000_....._....._000_....._0110011 RVI I R\n",
            "ILLEGAL",
        )

        # Directly verify duplicate derived `RvOpcode` detection in `validate_entries`.
        e1 = gen_decoder.IsaEntry(
            line_no=1,
            source_path="synthetic.def",
            mnemonic="foo.bar",
            pattern="0000000_....._....._000_....._0110011",
            mask=0xFE00707F,
            match=0x00000033,
            group="RVI",
            ext="I",
            inst_format="R",
            opcode_name="FOO_BAR",
            asm_name="FooBar",
        )
        e2 = gen_decoder.IsaEntry(
            line_no=2,
            source_path="synthetic.def",
            mnemonic="foo.baz",
            pattern="0100000_....._....._000_....._0110011",
            mask=0xFE00707F,
            match=0x40000033,
            group="RVI",
            ext="I",
            inst_format="R",
            opcode_name="FOO_BAR",
            asm_name="FooBaz",
        )
        with self.assertRaises(gen_decoder.ValidationError) as ctx:
            gen_decoder.validate_entries([e1, e2])
        self.assertIn("FOO_BAR", str(ctx.exception))

    def test_unknown_group_ext_format(self) -> None:
        self._assert_invalid(
            "add 0000000_....._....._000_....._0110011 BOGUS I R\n",
            "group",
        )
        self._assert_invalid(
            "add 0000000_....._....._000_....._0110011 RVI BOGUS R\n",
            "ext",
        )
        self._assert_invalid(
            "add 0000000_....._....._000_....._0110011 RVI I BOGUS\n",
            "format",
        )

    def test_format_vs_mask_violations(self) -> None:
        # R with fixed rd
        self._assert_invalid(
            "bad 0000000_....._....._000_00000_0110011 RVI I R\n",
            "rd",
        )
        # R with partially fixed rs2
        self._assert_invalid(
            "bad 0000000_0...._....._000_....._0110011 RVI I R\n",
            "rs2",
        )
        # I with fixed rd but unfixed imm12
        self._assert_invalid(
            "bad ............_....._000_00000_0010011 RVI I I\n",
            "I",
        )
        # I_SHAMT6 with unfixed bit 26
        self._assert_invalid(
            "bad 00000._......_....._001_....._0010011 RVI I I_SHAMT6\n",
            "I_SHAMT6",
        )
        # I_SHAMT5 with unfixed bit 25
        self._assert_invalid(
            "bad 000000._....._....._001_....._0011011 RVI I I_SHAMT5\n",
            "I_SHAMT5",
        )
        # S with fixed imm bit
        self._assert_invalid(
            "bad 0......_....._....._000_....._0100011 RVI I S\n",
            "S",
        )
        # B with fixed rs2
        self._assert_invalid(
            "bad ......._00000_....._000_....._1100011 RVI I B\n",
            "B",
        )
        # U with fixed rd
        self._assert_invalid(
            "bad ...................._00000_0110111 RVI I U\n",
            "U",
        )
        # J with fixed imm bit
        self._assert_invalid(
            "bad 0..................._....._1101111 RVI I J\n",
            "J",
        )
        # AMO with fixed aq bit
        self._assert_invalid(
            "bad 00000_0._....._....._010_....._0101111 RVA A AMO\n",
            "AMO",
        )
        # AMO with partially fixed rs2
        self._assert_invalid(
            "bad 00010_.._0000._....._010_....._0101111 RVA A AMO\n",
            "AMO",
        )
        # CSR with fixed csr bit
        self._assert_invalid(
            "bad 0..........._....._001_....._1110011 ZICSR ZICSR CSR\n",
            "CSR",
        )
        # FENCE with fixed pred bit
        self._assert_invalid(
            "bad ....0000...._....._000_....._0001111 RVI I FENCE\n",
            "FENCE",
        )
        # RS1_RS2 with unfixed rd
        self._assert_invalid(
            "bad 0001001_....._....._000_....._1110011 PRIV I RS1_RS2\n",
            "RS1_RS2",
        )
        # R_RM with fixed rm
        self._assert_invalid(
            "bad 0000000_....._....._000_....._1010011 RVF F R_RM\n",
            "R_RM",
        )
        # R4 with unfixed fmt
        self._assert_invalid(
            "bad ....._.._....._....._..._....._1000011 RVF F R4\n",
            "R4",
        )


class TestConditionalWriteAndCodegen(unittest.TestCase):
    """Verify atomic conditional writes and rendered C++20 header content."""

    def test_write_if_changed_preserves_mtime_when_unchanged(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "nested" / "generated"
            opcodes_hpp = out_dir / "frontend" / "rv64_opcodes_gen.hpp"
            table_hpp = out_dir / "frontend" / "rv64_decode_table_gen.hpp"
            asm_hpp = out_dir / "tests" / "rv64_asm_gen.hpp"

            cmd = [
                sys.executable,
                str(GEN_SCRIPT_PATH),
                "--input",
                str(ISA_DEF_PATH),
                "--out-opcodes",
                str(opcodes_hpp),
                "--out-table",
                str(table_hpp),
                "--out-asm",
                str(asm_hpp),
            ]
            res1 = subprocess.run(cmd, capture_output=True, text=True, check=False)
            self.assertEqual(res1.returncode, 0, msg=res1.stderr)
            self.assertTrue(opcodes_hpp.is_file())
            self.assertTrue(table_hpp.is_file())
            self.assertTrue(asm_hpp.is_file())

            # Backdate mtime to make any accidental rewrite immediately visible.
            old_mtime = time.time() - 120.0
            for path in (opcodes_hpp, table_hpp, asm_hpp):
                os.utime(path, (old_mtime, old_mtime))

            before = {
                p: p.stat().st_mtime_ns for p in (opcodes_hpp, table_hpp, asm_hpp)
            }

            res2 = subprocess.run(cmd, capture_output=True, text=True, check=False)
            self.assertEqual(res2.returncode, 0, msg=res2.stderr)

            after = {p: p.stat().st_mtime_ns for p in (opcodes_hpp, table_hpp, asm_hpp)}
            self.assertEqual(before, after, "Unchanged outputs must not be rewritten")

    def test_rendered_headers_contain_expected_symbols_and_signatures(self) -> None:
        entries = gen_decoder.parse_isa_def(ISA_DEF_PATH)
        gen_decoder.validate_entries(entries)

        opcodes_hpp = gen_decoder.render_opcodes_header(entries)
        self.assertIn("enum class RvOpcode : uint16_t", opcodes_hpp)
        self.assertIn("ILLEGAL = 0,", opcodes_hpp)
        self.assertIn("kRvOpcodeCount = 210;", opcodes_hpp)
        self.assertIn("RvOpcodeName(RvOpcode op) noexcept", opcodes_hpp)
        self.assertIn('"unknown"', opcodes_hpp)
        self.assertIn('"czero.eqz"', opcodes_hpp)
        self.assertIn('"cbo.zero"', opcodes_hpp)

        table_hpp = gen_decoder.render_decode_table_header(entries)
        self.assertIn("std::array<DecodeEntry, 209> kAllDecodeEntries", table_hpp)
        self.assertIn(
            "{0xF9F0707FU, 0x1000302FU, RvOpcode::LR_D, InstGroup::RVA, IsaExt::A, InstFormat::AMO}",
            table_hpp,
        )

        asm_hpp = gen_decoder.render_asm_header(entries)
        self.assertIn("namespace prism::test_asm {", asm_hpp)
        # Spot-check all 15 format families & subcases.
        expected_signatures = [
            "constexpr uint32_t Add(RegIdx rd, RegIdx rs1, RegIdx rs2) noexcept",
            "constexpr uint32_t Clz(RegIdx rd, RegIdx rs1) noexcept",
            "constexpr uint32_t Addi(RegIdx rd, RegIdx rs1, int32_t imm12) noexcept",
            "constexpr uint32_t CboZero(RegIdx rs1) noexcept",
            "constexpr uint32_t Slli(RegIdx rd, RegIdx rs1, uint32_t shamt) noexcept",
            "constexpr uint32_t Slliw(RegIdx rd, RegIdx rs1, uint32_t shamt) noexcept",
            "constexpr uint32_t Sd(RegIdx rs2, RegIdx rs1, int32_t imm12) noexcept",
            "constexpr uint32_t Beq(RegIdx rs1, RegIdx rs2, int32_t offset) noexcept",
            "constexpr uint32_t Lui(RegIdx rd, uint32_t imm20) noexcept",
            "constexpr uint32_t Jal(RegIdx rd, int32_t offset) noexcept",
            "constexpr uint32_t LrD(RegIdx rd, RegIdx rs1, bool aq = false, bool rl = false) noexcept",
            "constexpr uint32_t AmoaddD(RegIdx rd, RegIdx rs1, RegIdx rs2, bool aq = false, bool rl = false) noexcept",
            "constexpr uint32_t Csrrw(RegIdx rd, uint16_t csr, RegIdx rs1_or_zimm) noexcept",
            "constexpr uint32_t Fence(uint32_t pred = 0xFU, uint32_t succ = 0xFU, uint32_t fm = 0U) noexcept",
            "constexpr uint32_t SfenceVma(RegIdx rs1 = 0, RegIdx rs2 = 0) noexcept",
            "constexpr uint32_t FaddS(RegIdx rd, RegIdx rs1, RegIdx rs2, uint32_t rm = 7U) noexcept",
            "constexpr uint32_t FsqrtS(RegIdx rd, RegIdx rs1, uint32_t rm = 7U) noexcept",
            "constexpr uint32_t FmaddS(RegIdx rd, RegIdx rs1, RegIdx rs2, RegIdx rs3, uint32_t rm = 7U) noexcept",
            "constexpr uint32_t Ecall() noexcept",
        ]
        for sig in expected_signatures:
            self.assertIn(sig, asm_hpp)

        # Ensure signed immediates in static Pack* helpers are cast to uint32_t
        # before shifting/masking (located in tests/common/rv64_asm.hpp).
        rv64_asm_hpp = (REPO_ROOT / "tests" / "common" / "rv64_asm.hpp").read_text(
            encoding="utf-8"
        )
        self.assertIn("static_cast<uint32_t>(imm12)", rv64_asm_hpp)
        self.assertIn("static_cast<uint32_t>(offset)", rv64_asm_hpp)


if __name__ == "__main__":
    unittest.main()
