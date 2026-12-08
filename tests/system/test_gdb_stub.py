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


def _wait_for_gdb_banner(console: PtyConsole, port: int, timeout: float = 5.0) -> None:
    """Wait until `prism-rv` logs its bound GDB listen address on stderr."""
    assert console.proc is not None and console.proc.stderr is not None
    deadline = time.monotonic() + timeout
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
        _wait_for_gdb_banner(console, port)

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


def test_gdb_stub_xv6_smp3_threads_breakpoints_stepi_and_detach(
    prism_rv_bin: Path,
    xv6_dir: Path,
    xv6_disk_copy: Path,
) -> None:
    """Attach real riscv64-elf-gdb to 3-hart SMP xv6-riscv and verify multi-hart debugging."""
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
        "--smp",
        "3",
        "--gdb",
        f"127.0.0.1:{port}",
        "--exec",
        "jit",
    ]

    with PtyConsole(cmd) as console:
        _wait_for_gdb_banner(console, port)

        gdb_commands = [
            "set pagination off",
            "set confirm off",
            f"target remote 127.0.0.1:{port}",
            "info threads",
            "thread 1",
            'printf "H0_MHARTID=%lu H0_ENTRY=0x%lx\\n", (unsigned long)$mhartid, (unsigned long)$pc',
            "thread 2",
            'printf "H1_MHARTID=%lu H1_ENTRY=0x%lx\\n", (unsigned long)$mhartid, (unsigned long)$pc',
            "thread 3",
            'printf "H2_MHARTID=%lu H2_ENTRY=0x%lx\\n", (unsigned long)$mhartid, (unsigned long)$pc',
            # Step only Hart 1 (thread 2) at entry; Hart 0 and Hart 2 must stay frozen at 0x80000000.
            "thread 2",
            "stepi",
            'printf "AFTER_ENTRY_STEP_T2=0x%lx\\n", (unsigned long)$pc',
            "thread 1",
            'printf "FROZEN_T1=0x%lx\\n", (unsigned long)$pc',
            "thread 3",
            'printf "FROZEN_T3=0x%lx\\n", (unsigned long)$pc',
            # Continue to `scheduler` on any hart under Sv39 virtual memory.
            "b scheduler",
            "c",
            "bt",
            "info threads",
            'printf "SCHED_TID=%d SCHED_SATP=0x%lx\\n", $_thread, (unsigned long)$satp',
            'thread apply all printf "PRE_T%d=0x%lx\\n", $_thread, (unsigned long)$pc',
            "stepi",
            'thread apply all printf "POST_T%d=0x%lx\\n", $_thread, (unsigned long)$pc',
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
            timeout=45.0,
            check=False,
        )

        # After detach, all 3 harts must finish booting xv6 to the `$ ` prompt.
        pos = console.wait_for("xv6 kernel is booting", timeout=20.0)
        console.wait_for("hart 1 starting", timeout=20.0, start_pos=pos)
        console.wait_for("hart 2 starting", timeout=20.0, start_pos=pos)
        console.wait_for("$ ", timeout=30.0, start_pos=pos)
        exit_code = console.shutdown_ctrl_a_x(timeout=10.0)

    assert proc.returncode == 0, (
        f"riscv64-elf-gdb exited with {proc.returncode}\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    assert "warning: Target-supplied registers" not in proc.stderr, (
        f"Unexpected GDB XML warning:\n{proc.stderr}"
    )

    # All 3 harts must appear in `info threads` with their `qThreadExtraInfo` labels.
    assert "Hart 0" in proc.stdout, proc.stdout
    assert "Hart 1" in proc.stdout, proc.stdout
    assert "Hart 2" in proc.stdout, proc.stdout

    # Entry freeze: every hart starts at 0x80000000 with its own distinct `mhartid`.
    assert "H0_MHARTID=0 H0_ENTRY=0x80000000" in proc.stdout, proc.stdout
    assert "H1_MHARTID=1 H1_ENTRY=0x80000000" in proc.stdout, proc.stdout
    assert "H2_MHARTID=2 H2_ENTRY=0x80000000" in proc.stdout, proc.stdout

    # Entry single-step on thread 2 advances only Hart 1; threads 1 and 3 stay frozen.
    m_entry_step = re.search(r"AFTER_ENTRY_STEP_T2=(0x[0-9a-f]+)", proc.stdout)
    assert m_entry_step and int(m_entry_step.group(1), 16) != 0x80000000, proc.stdout
    assert "FROZEN_T1=0x80000000" in proc.stdout, proc.stdout
    assert "FROZEN_T3=0x80000000" in proc.stdout, proc.stdout

    # Breakpoint hit in `scheduler` with Sv39 active (`satp != 0`).
    assert "scheduler ()" in proc.stdout or "in scheduler" in proc.stdout, proc.stdout
    m_sched = re.search(r"SCHED_TID=(\d+) SCHED_SATP=(0x[0-9a-f]+)", proc.stdout)
    assert m_sched, proc.stdout
    sched_tid = int(m_sched.group(1))
    assert sched_tid in (1, 2, 3), proc.stdout
    assert int(m_sched.group(2), 16) != 0, proc.stdout

    # `stepi` after stopping in `scheduler` advances only the stopped hart;
    # sibling harts remain frozen at their exact pre-step PCs.
    pre_pcs = {int(t): int(pc, 16) for t, pc in re.findall(r"PRE_T(\d+)=(0x[0-9a-f]+)", proc.stdout)}
    post_pcs = {int(t): int(pc, 16) for t, pc in re.findall(r"POST_T(\d+)=(0x[0-9a-f]+)", proc.stdout)}
    assert set(pre_pcs.keys()) == {1, 2, 3}, proc.stdout
    assert set(post_pcs.keys()) == {1, 2, 3}, proc.stdout
    assert post_pcs[sched_tid] != pre_pcs[sched_tid], (
        f"Stepped thread {sched_tid} did not advance PC: {pre_pcs} -> {post_pcs}"
    )
    for tid in (1, 2, 3):
        if tid != sched_tid:
            assert post_pcs[tid] == pre_pcs[tid], (
                f"Sibling thread {tid} moved during stepi on thread {sched_tid}: {pre_pcs} -> {post_pcs}"
            )

    assert exit_code == 0, f"prism-rv exited with {exit_code}\nstderr:\n{console.stderr_text}"


def test_gdb_stub_xv6_smp3_watchpoints_rwatch_and_detach(
    prism_rv_bin: Path,
    xv6_dir: Path,
    xv6_disk_copy: Path,
) -> None:
    """Verify real riscv64-elf-gdb hardware `rwatch` (Z3) and `watch` (Z2) on 3-hart xv6."""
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
        "--smp",
        "3",
        "--gdb",
        f"127.0.0.1:{port}",
        "--exec",
        "jit",
    ]

    with PtyConsole(cmd) as console:
        _wait_for_gdb_banner(console, port)

        gdb_commands = [
            "set pagination off",
            "set confirm off",
            f"target remote 127.0.0.1:{port}",
            # Stop at `main` so file-static `started` is in lexical scope.
            "b main",
            "c",
            "delete",
            # 1. Hardware read watchpoint (`Z3`) on `started`: secondary hart(s) spin
            #    reading `while (started == 0);` while Hart 0 initializes the kernel.
            "rwatch started",
            "c",
            'printf "RWATCH_TID=%d RWATCH_VAL=%d\\n", $_thread, started',
            "delete",
            # 2. Hardware write watchpoint (`Z2`) on `started`: Hart 0 sets `started = 1`,
            #    exercising GNU GDB's RISC-V `have_nonsteppable_watchpoint` remove-step-reinsert.
            "watch started",
            "c",
            'printf "WATCH_TID=%d WATCH_VAL=%d\\n", $_thread, started',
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
            timeout=45.0,
            check=False,
        )

        # After deleting watchpoints and detaching, all 3 harts boot xv6 cleanly.
        pos = console.wait_for("xv6 kernel is booting", timeout=20.0)
        console.wait_for("hart 1 starting", timeout=20.0, start_pos=pos)
        console.wait_for("hart 2 starting", timeout=20.0, start_pos=pos)
        console.wait_for("$ ", timeout=30.0, start_pos=pos)
        exit_code = console.shutdown_ctrl_a_x(timeout=10.0)

    assert proc.returncode == 0, (
        f"riscv64-elf-gdb exited with {proc.returncode}\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    assert "warning: Target-supplied registers" not in proc.stderr, (
        f"Unexpected GDB XML warning:\n{proc.stderr}"
    )
    assert "Hardware read watchpoint" in proc.stdout, proc.stdout
    assert "RWATCH_VAL=0" in proc.stdout, proc.stdout
    assert "Hardware watchpoint" in proc.stdout, proc.stdout
    assert "Old value = 0" in proc.stdout and "New value = 1" in proc.stdout, proc.stdout
    assert "WATCH_VAL=1" in proc.stdout, proc.stdout
    assert exit_code == 0, f"prism-rv exited with {exit_code}\nstderr:\n{console.stderr_text}"
