"""End-to-end GDB Remote Stub verification using real riscv64-elf-gdb on xv6-riscv."""

from __future__ import annotations

import os
import re
import select
import shutil
import socket
import subprocess
import time
from pathlib import Path

import pytest

from conftest import PtyConsole


def _find_riscv_gdb() -> str | None:
    """Locate an installed RISC-V GDB binary (Homebrew riscv64-elf-gdb or multiarch)."""
    for candidate in (
        "riscv64-elf-gdb",
        "/opt/homebrew/bin/riscv64-elf-gdb",
        "riscv64-unknown-elf-gdb",
        "gdb-multiarch",
    ):
        found = shutil.which(candidate)
        if found:
            return found
        if os.path.isabs(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_gdb_stub_xv6_breakpoints_backtrace_regs_stepi_and_detach(
    prism_rv_bin: Path,
    xv6_dir: Path,
    xv6_disk_copy: Path,
) -> None:
    """Attach real riscv64-elf-gdb to prism-rv booting xv6-riscv and verify full workflow."""
    gdb_bin = _find_riscv_gdb()
    if gdb_bin is None:
        pytest.skip("riscv64-elf-gdb / gdb-multiarch not installed")

    kernel = xv6_dir / "kernel" / "kernel"
    port = _pick_free_port()

    cmd = [
        str(prism_rv_bin),
        "--kernel",
        str(kernel),
        "--drive",
        str(xv6_disk_copy),
        "--gdb",
        f"127.0.0.1:{port}",
        "--exec",
        "jit",
    ]

    with PtyConsole(cmd) as console:
        # Read the GDB listen banner directly from `proc.stderr` so we know the
        # socket is bound and listening without opening a throwaway probe client.
        assert console.proc is not None and console.proc.stderr is not None
        deadline = time.monotonic() + 5.0
        stderr_banner = ""
        while f"127.0.0.1:{port}" not in stderr_banner:
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError(
                    f"prism-rv did not print GDB listen banner.\nstderr:\n{stderr_banner}"
                )
            ready, _, _ = select.select([console.proc.stderr], [], [], min(rem, 0.2))
            if ready:
                chunk = os.read(console.proc.stderr.fileno(), 4096)
                if not chunk:
                    raise RuntimeError(
                        f"prism-rv exited prematurely.\nstderr:\n{stderr_banner}"
                    )
                stderr_banner += chunk.decode("utf-8", errors="replace")

        gdb_commands = [
            "set pagination off",
            "set confirm off",
            f"target remote 127.0.0.1:{port}",
            "printf \"ENTRY_PC=0x%lx\\n\", (unsigned long)$pc",
            "b main",
            "c",
            "bt",
            "x/4i $pc",
            "info registers pc sp satp sstatus",
            "printf \"FCSR=0x%x\\n\", (unsigned int)$fcsr",
            "p $ft0",
            "printf \"BEFORE_STEP=0x%lx\\n\", (unsigned long)$pc",
            "stepi",
            "printf \"AFTER_STEP=0x%lx\\n\", (unsigned long)$pc",
            "b scheduler",
            "c",
            "bt",
            "printf \"SCHED_SATP=0x%lx\\n\", (unsigned long)$satp",
            "delete",
            "b syscall",
            "c",
            "bt",
            "delete",
            "detach",
            "quit",
        ]

        gdb_argv = [gdb_bin, "-nx", "-batch", str(kernel)]
        for ex in gdb_commands:
            gdb_argv.extend(["-ex", ex])

        proc = subprocess.run(
            gdb_argv,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=30.0,
            check=False,
        )

        # After detach, xv6 must finish booting to the interactive `$ ` shell.
        pos = console.wait_for("xv6 kernel is booting", timeout=20.0)
        console.wait_for("$ ", timeout=30.0, start_pos=pos)
        exit_code = console.shutdown_ctrl_a_x(timeout=10.0)

    assert proc.returncode == 0, (
        f"riscv64-elf-gdb exited with {proc.returncode}\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    assert "warning: Target-supplied registers" not in proc.stderr, (
        f"Unexpected GDB XML warning:\n{proc.stderr}"
    )
    assert "ENTRY_PC=0x80000000" in proc.stdout, proc.stdout

    # Verify `stepi` actually advanced `$pc`.
    m_before = re.search(r"BEFORE_STEP=(0x[0-9a-f]+)", proc.stdout)
    m_after = re.search(r"AFTER_STEP=(0x[0-9a-f]+)", proc.stdout)
    assert m_before and m_after, proc.stdout
    assert int(m_after.group(1), 16) != int(m_before.group(1), 16), proc.stdout

    # Verify `main`, `scheduler` (with Sv39 `satp != 0`), and `syscall` (`usertrap` caller) hit.
    assert "main ()" in proc.stdout or "in main" in proc.stdout, proc.stdout
    assert "scheduler ()" in proc.stdout or "in scheduler" in proc.stdout, proc.stdout
    assert "syscall ()" in proc.stdout or "in syscall" in proc.stdout, proc.stdout
    assert "usertrap" in proc.stdout, proc.stdout
    assert "FCSR=0x" in proc.stdout, proc.stdout

    m_satp = re.search(r"SCHED_SATP=(0x[0-9a-f]+)", proc.stdout)
    assert m_satp and int(m_satp.group(1), 16) != 0, proc.stdout

    assert exit_code == 0, f"prism-rv exited with {exit_code}\nstderr:\n{console.stderr_text}"
