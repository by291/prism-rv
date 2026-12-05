"""Parametrized pytest runner for official riscv-tests ELF binaries (JIT + IR-interp)."""

from __future__ import annotations

from pathlib import Path
import subprocess

import pytest

from conftest import RISCV_TESTS_SUITES, resolve_riscv_tests_dir

# Explicit exclusion table for genuinely out-of-scope Phase 1 privilege tests
# (e.g., tests strictly requiring hardware PMP enforcement, writable misa.C,
# or hardware debug triggers if not self-skipping). All current upstream
# rv64u{i,m,a,c}-p-*, rv64ui-v-*, rv64mi-p-*, and rv64si-p-* tests either pass
# directly or self-skip via spec-legal CSR checks (e.g., tdata1 == 0, G == 0
# PMP granularity, read-only misa.C), so no exclusions are currently required.
EXCLUDED_TESTS: dict[str, str] = {}

EXEC_MODES = ("jit", "ir-interp")


def _is_elf_file(path: Path) -> bool:
    if not path.is_file() or path.suffix:
        return False
    try:
        with path.open("rb") as handle:
            return handle.read(4) == b"\x7fELF"
    except OSError:
        return False


def _discover_cases():
    isa_dir = resolve_riscv_tests_dir()
    if isa_dir is None:
        return [
            pytest.param(
                None,
                None,
                "jit",
                id="riscv-tests-not-configured",
                marks=pytest.mark.skip(
                    reason="RISCV_TESTS_DIR is not set; see tests/system/README.md for setup instructions."
                ),
            )
        ]

    if not isa_dir.is_dir():
        return [
            pytest.param(
                "invalid-dir",
                isa_dir,
                "jit",
                id="invalid-riscv-tests-dir",
            )
        ]

    elfs = sorted(
        (p for p in isa_dir.iterdir() if p.name.startswith(RISCV_TESTS_SUITES) and _is_elf_file(p)),
        key=lambda p: p.name,
    )
    if not elfs:
        return [
            pytest.param(
                "no-elfs-found",
                isa_dir,
                "jit",
                id="no-riscv-tests-elfs",
            )
        ]

    params = []
    for elf in elfs:
        for mode in EXEC_MODES:
            test_id = f"{elf.name}[{mode}]"
            reason = EXCLUDED_TESTS.get(elf.name)
            if reason is not None:
                params.append(
                    pytest.param(
                        elf.name,
                        elf,
                        mode,
                        id=test_id,
                        marks=pytest.mark.skip(reason=f"Excluded (Phase 1 scope): {reason}"),
                    )
                )
            else:
                params.append(pytest.param(elf.name, elf, mode, id=test_id))
    return params


def test_riscv_tests_suites_complete(riscv_tests_dir: Path) -> None:
    """Verify every expected ISA suite has built ELFs when RISCV_TESTS_DIR is configured."""
    present = {
        p.name for p in riscv_tests_dir.iterdir() if p.name.startswith(RISCV_TESTS_SUITES) and _is_elf_file(p)
    }
    missing_suites = [
        prefix for prefix in RISCV_TESTS_SUITES if not any(name.startswith(prefix) for name in present)
    ]
    assert not missing_suites, (
        f"Missing built ELFs for suite(s) {missing_suites} in {riscv_tests_dir}. "
        "Rebuild riscv-tests/isa following tests/system/README.md."
    )


@pytest.mark.parametrize("test_name,elf_path,exec_mode", _discover_cases())
def test_riscv_test_elf(
    prism_rv_bin: Path,
    test_name: str,
    elf_path: Path,
    exec_mode: str,
) -> None:
    """Execute one riscv-tests ELF under prism-rv --htif and assert HTIF tohost == 1 (exit 0)."""
    if test_name == "invalid-dir":
        pytest.fail(f"RISCV_TESTS_DIR does not exist: {elf_path}")
    if test_name == "no-elfs-found":
        pytest.fail(
            f"No matching riscv-tests ELFs ({', '.join(RISCV_TESTS_SUITES)}*) found in {elf_path}"
        )

    proc = subprocess.run(
        [
            str(prism_rv_bin),
            "--kernel",
            str(elf_path),
            "--exec",
            exec_mode,
            "--htif",
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=30,
        check=False,
    )

    assert "WFI executed with no enabled timers or stdin source; halting" not in proc.stderr, (
        f"{test_name} [{exec_mode}] halted on WFI instead of writing HTIF tohost.\n"
        f"stderr:\n{proc.stderr}"
    )
    assert proc.returncode == 0, (
        f"{test_name} [{exec_mode}] failed with exit code {proc.returncode} "
        f"(HTIF test case index = {proc.returncode}).\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
